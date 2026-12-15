// SPDX-FileCopyrightText: 2026 ReallyMe Technologies Limited
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Opt-in DFT operations that preserve zeroizing ownership.

use alloc::vec::Vec;

use p3_field::{PackedValue, PrimeCharacteristicRing, TwoAdicField};
use p3_matrix::Matrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_matrix::secret::ZeroizingRowMajorMatrix;
use p3_matrix::util::reverse_matrix_index_bits;
use p3_maybe_rayon::prelude::*;
use p3_util::{log2_strict_usize, reverse_bits_len};
use thiserror::Error;

use crate::util::coset_shift_cols;

/// Queried rows evaluated together in one pass over the retained
/// coefficients, so each coefficient row is read once per block of rows
/// rather than once per row.
const HORNER_ROWS_PER_PASS: usize = 8;

/// Stable failure classes for secret-memory DFT operations.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SecretDftError {
    /// The matrix has zero width or a backing length inconsistent with its width.
    #[error("secret DFT matrix shape is invalid")]
    InvalidShape,
    /// The input height is zero or not a power of two.
    #[error("secret DFT input height must be a nonzero power of two")]
    InvalidHeight,
    /// Output dimensions cannot be represented by `usize`.
    #[error("secret DFT output dimensions overflow")]
    SizeOverflow,
    /// The output allocation could not be reserved.
    #[error("secret DFT output allocation failed")]
    AllocationFailed,
    /// Recomputing no rows cannot produce a usable MMCS opening.
    #[error("secret DFT row query set is empty")]
    EmptyQuerySet,
    /// A requested physical row does not exist in the extended domain.
    #[error("secret DFT row query index is out of bounds")]
    QueryIndexOutOfBounds { index: usize, height: usize },
}

/// DFT operations whose secret-derived matrix allocation remains guarded.
///
/// Implementations must not release any superseded backing allocation before
/// it has been erased. Errors leave `matrix` under the caller's existing
/// zeroizing owner.
pub trait SecretTwoAdicSubgroupDft<F>
where
    F: TwoAdicField + zeroize::Zeroize,
{
    /// Replace subgroup evaluations with polynomial coefficients in place.
    fn idft_batch_secret(
        &self,
        matrix: &mut ZeroizingRowMajorMatrix<F>,
    ) -> Result<(), SecretDftError>;

    /// Replace polynomial coefficients with subgroup evaluations in place.
    fn dft_batch_secret(
        &self,
        matrix: &mut ZeroizingRowMajorMatrix<F>,
    ) -> Result<(), SecretDftError>;

    /// Replace coset evaluations with polynomial coefficients in place.
    fn coset_idft_batch_secret(
        &self,
        matrix: &mut ZeroizingRowMajorMatrix<F>,
        shift: F,
    ) -> Result<(), SecretDftError>;

    /// Replace `matrix` with its low-degree extension over `shift * K`.
    fn coset_lde_batch_secret(
        &self,
        matrix: &mut ZeroizingRowMajorMatrix<F>,
        added_bits: usize,
        shift: F,
    ) -> Result<(), SecretDftError>;

    /// Replace `matrix` with its LDE while retaining the compact,
    /// coset-adjusted coefficients needed to reconstruct committed rows.
    ///
    /// The returned coefficients are in natural degree order. Their guarded
    /// allocation is smaller than the LDE by the configured blowup factor and
    /// must remain secret until every requested opening row has been emitted.
    fn coset_lde_batch_secret_with_coefficients(
        &self,
        matrix: &mut ZeroizingRowMajorMatrix<F>,
        added_bits: usize,
        shift: F,
    ) -> Result<ZeroizingRowMajorMatrix<F>, SecretDftError>;

    /// Replace evaluations over the subgroup with the compact, natural-order
    /// coefficients of the polynomial over the coset `shift * K`, exactly as
    /// [`Self::coset_lde_batch_secret_with_coefficients`] retains them, without
    /// building the LDE.
    fn coset_coefficients_secret(
        &self,
        matrix: &mut ZeroizingRowMajorMatrix<F>,
        shift: F,
    ) -> Result<(), SecretDftError> {
        self.idft_batch_secret(matrix)?;
        coset_shift_cols(matrix, shift);
        Ok(())
    }

    /// Rebuild columns `columns` of the bit-reversed LDE committed by the PCS
    /// from its retained natural-order, coset-adjusted coefficients.
    ///
    /// Columns transform independently, so the result equals those columns
    /// of [`Self::recompute_coset_lde_secret`] while the transient allocation
    /// is bounded by the block.
    fn recompute_coset_lde_columns_secret(
        &self,
        coefficients: &ZeroizingRowMajorMatrix<F>,
        columns: core::ops::Range<usize>,
        added_bits: usize,
    ) -> Result<ZeroizingRowMajorMatrix<F>, SecretDftError> {
        let width = coefficients.width;
        if width == 0
            || columns.is_empty()
            || columns.end > width
            || !coefficients.values.len().is_multiple_of(width)
        {
            return Err(SecretDftError::InvalidShape);
        }
        let block_width = columns.len();
        let block_len = (coefficients.values.len() / width)
            .checked_mul(block_width)
            .ok_or(SecretDftError::SizeOverflow)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(block_len)
            .map_err(|_| SecretDftError::AllocationFailed)?;
        for row in coefficients.values.chunks_exact(width) {
            values.extend_from_slice(
                row.get(columns.clone())
                    .ok_or(SecretDftError::InvalidShape)?,
            );
        }
        let block = ZeroizingRowMajorMatrix::new(RowMajorMatrix::new(values, block_width));
        self.recompute_coset_lde_secret(&block, added_bits)
    }

    /// Rebuild the complete bit-reversed LDE committed by the PCS from its
    /// retained natural-order, coset-adjusted coefficients.
    ///
    /// This is the bounded-memory counterpart to retaining an LDE for the
    /// lifetime of a proof. Callers can erase committed value leaves after
    /// commitment, reconstruct one matrix for its final reduction, and erase
    /// that temporary matrix immediately afterward. The returned ordering is
    /// the physical ordering expected by the MMCS and therefore deliberately
    /// differs from [`Self::dft_batch_secret`]'s natural evaluation order.
    fn recompute_coset_lde_secret(
        &self,
        coefficients: &ZeroizingRowMajorMatrix<F>,
        added_bits: usize,
    ) -> Result<ZeroizingRowMajorMatrix<F>, SecretDftError> {
        if coefficients.width == 0 || !coefficients.values.len().is_multiple_of(coefficients.width)
        {
            return Err(SecretDftError::InvalidShape);
        }
        let coefficient_height = coefficients.height();
        if coefficient_height == 0 || !coefficient_height.is_power_of_two() {
            return Err(SecretDftError::InvalidHeight);
        }

        let added_bits_u32 = u32::try_from(added_bits).map_err(|_| SecretDftError::SizeOverflow)?;
        let lde_height = coefficient_height
            .checked_shl(added_bits_u32)
            .ok_or(SecretDftError::SizeOverflow)?;
        let coefficient_len = coefficient_height
            .checked_mul(coefficients.width)
            .ok_or(SecretDftError::SizeOverflow)?;
        let output_len = lde_height
            .checked_mul(coefficients.width)
            .ok_or(SecretDftError::SizeOverflow)?;

        let mut values = Vec::new();
        values
            .try_reserve_exact(output_len)
            .map_err(|_| SecretDftError::AllocationFailed)?;
        values.extend_from_slice(
            coefficients
                .values
                .get(..coefficient_len)
                .ok_or(SecretDftError::InvalidShape)?,
        );
        values.resize(output_len, F::ZERO);

        let mut lde = ZeroizingRowMajorMatrix::new(RowMajorMatrix::new(values, coefficients.width));
        self.dft_batch_secret(&mut lde)?;
        reverse_matrix_index_bits(&mut lde);
        Ok(lde)
    }

    /// Recompute selected physical rows of a bit-reversed LDE from retained
    /// natural-order, coset-adjusted coefficients.
    ///
    /// `indices` use the exact physical row numbering committed by the PCS.
    /// The returned matrix follows query order and remains zeroizing because
    /// the rows are witness-derived until they are deliberately disclosed.
    fn recompute_coset_lde_rows_secret(
        &self,
        coefficients: &ZeroizingRowMajorMatrix<F>,
        added_bits: usize,
        indices: &[usize],
    ) -> Result<ZeroizingRowMajorMatrix<F>, SecretDftError> {
        if coefficients.width == 0 || !coefficients.values.len().is_multiple_of(coefficients.width)
        {
            return Err(SecretDftError::InvalidShape);
        }
        let coefficient_height = coefficients.height();
        if coefficient_height == 0 || !coefficient_height.is_power_of_two() {
            return Err(SecretDftError::InvalidHeight);
        }
        if indices.is_empty() {
            return Err(SecretDftError::EmptyQuerySet);
        }

        let added_bits_u32 = u32::try_from(added_bits).map_err(|_| SecretDftError::SizeOverflow)?;
        let lde_height = coefficient_height
            .checked_shl(added_bits_u32)
            .ok_or(SecretDftError::SizeOverflow)?;
        for &index in indices {
            if index >= lde_height {
                return Err(SecretDftError::QueryIndexOutOfBounds {
                    index,
                    height: lde_height,
                });
            }
        }

        let output_len = indices
            .len()
            .checked_mul(coefficients.width)
            .ok_or(SecretDftError::SizeOverflow)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(output_len)
            .map_err(|_| SecretDftError::AllocationFailed)?;
        output.resize(output_len, F::ZERO);

        let log_lde_height = log2_strict_usize(lde_height);
        let generator = F::two_adic_generator(log_lde_height);
        // The evaluation points are public: they follow the query indices.
        let mut points = Vec::new();
        points
            .try_reserve_exact(indices.len())
            .map_err(|_| SecretDftError::AllocationFailed)?;
        for &physical_index in indices {
            let natural_index = reverse_bits_len(physical_index, log_lde_height);
            let exponent =
                u64::try_from(natural_index).map_err(|_| SecretDftError::SizeOverflow)?;
            points.push(generator.exp_u64(exponent));
        }
        // Each queried row is an independent Horner evaluation of every
        // column. Blocks of rows are evaluated in parallel; within a block,
        // each coefficient row is applied to every row of the block while it
        // is cached, and the columns are evaluated with packed arithmetic.
        let width = coefficients.width;
        let block_len = width
            .checked_mul(HORNER_ROWS_PER_PASS)
            .ok_or(SecretDftError::SizeOverflow)?;
        output
            .par_chunks_mut(block_len)
            .zip(points.par_chunks(HORNER_ROWS_PER_PASS))
            .for_each(|(block, block_points)| {
                let mut packed_points = [F::Packing::ZERO; HORNER_ROWS_PER_PASS];
                for (packed_point, &point) in packed_points.iter_mut().zip(block_points) {
                    *packed_point = F::Packing::from(point);
                }
                for coefficient_row in coefficients.row_slices().rev() {
                    let (packed_coefficients, suffix_coefficients) =
                        F::Packing::pack_slice_with_suffix(coefficient_row);
                    for ((output_row, &point), &packed_point) in block
                        .chunks_exact_mut(width)
                        .zip(block_points)
                        .zip(&packed_points)
                    {
                        let (packed_values, suffix_values) =
                            F::Packing::pack_slice_with_suffix_mut(output_row);
                        for (value, &coefficient) in
                            packed_values.iter_mut().zip(packed_coefficients)
                        {
                            *value = *value * packed_point + coefficient;
                        }
                        for (value, &coefficient) in
                            suffix_values.iter_mut().zip(suffix_coefficients)
                        {
                            *value = *value * point + coefficient;
                        }
                    }
                }
            });

        Ok(ZeroizingRowMajorMatrix::new(RowMajorMatrix::new(
            output,
            coefficients.width,
        )))
    }
}
