// SPDX-FileCopyrightText: 2026 ReallyMe Technologies Limited
// SPDX-License-Identifier: MIT OR Apache-2.0

//! AIRs bound once to the data every proof of them shares.
//!
//! The batch data and each AIR's quotient sizing follow from the AIRs and
//! their trace degrees alone, yet deriving them evaluates every constraint
//! symbolically. A [`PreparedBatch`] derives them once; the prepared prover
//! and verifier entry points reuse them instead of repeating that analysis
//! for every proof.

use alloc::vec::Vec;

use p3_air::symbolic::{AirLayout, SymbolicExpressionExt, UndeclaredNextRowRead};
use p3_air::{Air, BaseAir};
use p3_commit::Pcs;
use p3_field::{Algebra, BasedVectorSpace};
use p3_lookup::InteractionSymbolicBuilder;
use p3_lookup::logup::LogUpGadget;
use p3_uni_stark::{AirConstraints, ProvingError};
use thiserror::Error;

use crate::common::{CommonData, ProverData};
use crate::config::{Challenge, PcsProverError, StarkGenericConfig as SGC, Val};
use crate::symbolic::evaluate_constraints;

/// Failure to prepare a batch.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PreparedBatchError<E> {
    /// Deriving the batch data or checking an AIR failed.
    #[error(transparent)]
    Proving(#[from] ProvingError<E>),
    /// An extended trace degree is smaller than the zero-knowledge blowup
    /// or too large to address.
    #[error("air {air}: extended trace degree bits {degree_bits} are out of range")]
    DegreeBits {
        /// The instance index.
        air: usize,
        /// The extended degree bits given for it.
        degree_bits: usize,
    },
    /// The number of extended trace degrees differs from the number of AIRs.
    #[error("{airs} AIRs but {degrees} extended trace degrees")]
    DegreeCount {
        /// The number of AIRs.
        airs: usize,
        /// The number of extended trace degrees.
        degrees: usize,
    },
}

/// The quotient sizing of one AIR over one base trace domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct QuotientShape {
    /// Log2 of the base trace height the sizing was derived for.
    pub(crate) base_degree_bits: usize,
    /// Log2 of the number of quotient chunks before zero-knowledge padding.
    pub(crate) log_num_quotient_chunks: usize,
}

/// AIRs together with the batch data and quotient sizing derived from them.
///
/// The fields are private and nothing mutates them after construction, so
/// the derived data always describes the AIRs this value holds. Use
/// [`crate::verify_batch_prepared`] and, with the `secret-memory` feature,
/// `prove_batch_secret_prepared`.
pub struct PreparedBatch<SC: SGC, A> {
    airs: Vec<A>,
    data: ProverData<SC>,
    shapes: Vec<QuotientShape>,
}

impl<SC, A> PreparedBatch<SC, A>
where
    SC: SGC,
    Challenge<SC>: BasedVectorSpace<Val<SC>>,
    SymbolicExpressionExt<Val<SC>, SC::Challenge>: Algebra<SC::Challenge>,
    A: Air<InteractionSymbolicBuilder<Val<SC>, SC::Challenge>>,
{
    /// Derives the batch data and quotient sizing of `airs` for extended
    /// trace degrees `trace_ext_degree_bits`, as
    /// [`ProverData::from_airs_and_degrees`] does, and checks each AIR's
    /// next-row declaration as the prover and verifier would.
    pub fn new(
        config: &SC,
        airs: Vec<A>,
        trace_ext_degree_bits: &[usize],
    ) -> Result<Self, PreparedBatchError<PcsProverError<SC>>> {
        if airs.len() != trace_ext_degree_bits.len() {
            return Err(PreparedBatchError::DegreeCount {
                airs: airs.len(),
                degrees: trace_ext_degree_bits.len(),
            });
        }
        let pcs = config.pcs();
        let is_zk = config.is_zk();
        // Degrees are checked before the batch data is derived from them: an
        // extended height must cover the zero-knowledge blowup and fit `usize`.
        let mut degrees = Vec::with_capacity(airs.len());
        for (air, &degree_bits) in trace_ext_degree_bits.iter().enumerate() {
            let out_of_range = PreparedBatchError::DegreeBits { air, degree_bits };
            if degree_bits >= usize::BITS as usize {
                return Err(out_of_range);
            }
            let base_degree_bits = degree_bits.checked_sub(is_zk).ok_or(out_of_range)?;
            degrees.push((base_degree_bits, 1_usize << base_degree_bits));
        }
        let data = ProverData::from_airs_and_degrees(config, &airs, trace_ext_degree_bits)?;
        let lookup_gadget = LogUpGadget::new();
        let mut shapes = Vec::with_capacity(airs.len());
        for (index, (air, &(base_degree_bits, degree))) in airs.iter().zip(&degrees).enumerate() {
            let layout = AirLayout {
                preprocessed_width: preprocessed_width(&data.common, index),
                main_width: air.width(),
                num_public_values: air.num_public_values(),
                num_periodic_columns: air.num_periodic_columns(),
                ..Default::default()
            };
            let evaluated = evaluate_constraints::<_, SC::Challenge, A, _>(
                air,
                layout,
                &data.common.lookups[index],
                &lookup_gadget,
            );
            let constraints = AirConstraints::new(air, evaluated);
            constraints.check_next_row_reads().map_err(
                |UndeclaredNextRowRead { trace, column }| ProvingError::UndeclaredNextRowRead {
                    air: Some(index),
                    trace,
                    column,
                },
            )?;
            let log_num_quotient_chunks = constraints.log_num_quotient_chunks(
                <SC::Pcs as Pcs<SC::Challenge, SC::Challenger>>::natural_domain_for_degree(
                    pcs, degree,
                ),
                is_zk,
            );
            shapes.push(QuotientShape {
                base_degree_bits,
                log_num_quotient_chunks,
            });
        }
        Ok(Self { airs, data, shapes })
    }
}

impl<SC: SGC, A> PreparedBatch<SC, A> {
    /// The AIRs, in batch order.
    pub fn airs(&self) -> &[A] {
        &self.airs
    }

    /// The batch data the prover uses.
    pub const fn prover_data(&self) -> &ProverData<SC> {
        &self.data
    }

    /// The batch data the verifier uses.
    pub const fn common(&self) -> &CommonData<SC> {
        &self.data.common
    }

    /// The quotient sizing of each AIR, in batch order.
    pub(crate) fn shapes(&self) -> &[QuotientShape] {
        &self.shapes
    }
}

/// The derived quotient chunk count for instance `index` over a base trace
/// domain of `base_degree_bits`, when `shapes` holds one for that domain.
pub(crate) fn prepared_log_num_quotient_chunks(
    shapes: Option<&[QuotientShape]>,
    index: usize,
    base_degree_bits: usize,
) -> Option<usize> {
    shapes
        .and_then(|shapes| shapes.get(index))
        .filter(|shape| shape.base_degree_bits == base_degree_bits)
        .map(|shape| shape.log_num_quotient_chunks)
}

fn preprocessed_width<SC: SGC>(common: &CommonData<SC>, index: usize) -> usize {
    common
        .preprocessed
        .as_ref()
        .and_then(|global| global.instances[index].as_ref())
        .map_or(0, |meta| meta.width)
}

impl<SC: SGC, A: BaseAir<Val<SC>>> core::fmt::Debug for PreparedBatch<SC, A> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("PreparedBatch")
            .field("airs", &self.airs.len())
            .field("shapes", &self.shapes)
            .finish_non_exhaustive()
    }
}
