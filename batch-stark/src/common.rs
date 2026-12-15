// Modified by ReallyMe Technologies Limited, 2026.
// SPDX-FileCopyrightText: 2026 ReallyMe Technologies Limited
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared data between batch-STARK prover and verifier.
//!
//! This module is intended to store per-instance data that is common to both
//! proving and verification, such as lookup tables and preprocessed traces.
//!
//! The preprocessed support integrates with `p3-uni-stark`'s transparent
//! preprocessed columns API, but batches all preprocessed traces into a single
//! global commitment (one matrix per instance that uses preprocessed columns).

use alloc::vec;
use alloc::vec::Vec;

use p3_air::Air;
use p3_air::symbolic::{AirLayout, SymbolicExpressionExt};
use p3_commit::{Pcs, PolynomialSpace, UnivariateStarkPcs};
use p3_field::{Algebra, BasedVectorSpace};
use p3_lookup::{InteractionSymbolicBuilder, Kind, LogUpGadget, Lookups};
use p3_matrix::Matrix;
use p3_uni_stark::{BatchPreparationErrorReason as Reason, Val, validate_degree_bits};
use p3_util::{checked_pow2, log2_strict_usize};

use crate::ProvingError;
use crate::config::{Challenge, Commitment, Domain, PcsProverError, StarkGenericConfig as SGC};
#[cfg(feature = "secret-memory")]
use crate::prover::GuardedStarkInstance;
use crate::prover::StarkInstance;
use crate::symbolic::get_log_num_quotient_chunks_for_domain;

/// Per-instance metadata for a preprocessed trace that lives inside a
/// global preprocessed commitment.
#[derive(Clone)]
pub struct PreprocessedInstanceMeta {
    /// Index of this instance's preprocessed matrix inside the global [`Pcs`]
    /// commitment / prover data.
    pub matrix_index: usize,
    /// Width (number of columns) of the preprocessed trace.
    pub width: usize,
    /// Log2 of the extended trace degree for this instance's preprocessed trace.
    ///
    /// This matches the log2 of the main trace degree (with ZK padding)
    /// for that instance.
    pub degree_bits: usize,
}

/// Global preprocessed data shared by all batch-STARK instances.
///
/// This batches all per-instance preprocessed traces into a single [`Pcs`]
/// commitment, while keeping a mapping from instance index to matrix index
/// and per-matrix metadata.
pub struct GlobalPreprocessed<SC: SGC> {
    /// Single [`Pcs`] commitment to all preprocessed traces (one matrix per
    /// instance that defines preprocessed columns).
    pub commitment: Commitment<SC>,
    /// For each STARK instance, optional metadata describing its preprocessed
    /// trace inside the global commitment.
    ///
    /// `instances[i] == None` means instance `i` has no preprocessed columns.
    pub instances: Vec<Option<PreprocessedInstanceMeta>>,
    /// Mapping from preprocessed matrix index to the corresponding instance index.
    ///
    /// This allows building per-matrix opening schedules and routing opened
    /// values back to instances.
    pub matrix_to_instance: Vec<usize>,
}

/// Struct storing data common to both the prover and verifier.
// TODO: Optionally cache a single challenger seed for transparent
//       preprocessed data (per-instance widths + global root), so
//       prover and verifier don't have to recompute/rehash it each run.
pub struct CommonData<SC: SGC> {
    /// Optional global preprocessed commitment shared by all instances.
    ///
    /// When `None`, no instance uses preprocessed columns.
    pub preprocessed: Option<GlobalPreprocessed<SC>>,
    /// The lookups used by each STARK instance.
    /// There is one `Lookups<Val<SC>>` per STARK instance.
    /// They are stored in the same order as the STARK instance inputs provided to `new`.
    pub lookups: Vec<Lookups<Val<SC>>>,
}

/// Prover-exclusive data not shared with the verifier.
///
/// This contains the PCS prover data for preprocessed traces, which is only
/// needed during proving.
pub struct ProverOnlyData<SC: SGC> {
    /// PCS prover data for preprocessed traces.
    ///
    /// Present only when at least one instance has preprocessed columns.
    pub preprocessed_prover_data:
        Option<<SC::Pcs as Pcs<Challenge<SC>, SC::Challenger>>::ProverData>,
}

/// Combined prover data containing both common and prover-only data.
///
/// This is a convenience struct that bundles [`CommonData`] (shared with verifier)
/// and [`ProverOnlyData`] (prover-exclusive) together.
pub struct ProverData<SC: SGC> {
    /// Data shared between prover and verifier.
    pub common: CommonData<SC>,
    /// Prover-exclusive data.
    pub prover_only: ProverOnlyData<SC>,
}

impl<SC: SGC> CommonData<SC> {
    pub const fn new(
        preprocessed: Option<GlobalPreprocessed<SC>>,
        lookups: Vec<Lookups<Val<SC>>>,
    ) -> Self {
        Self {
            preprocessed,
            lookups,
        }
    }

    /// A valid local lookup balances within its own instance. With global
    /// lookups in only one instance, the batch sum forces its terminal to
    /// zero too. Two global participants can have nonzero cancelling sums.
    ///
    /// Decide from public layout alone. Inspecting the actual sums would
    /// make the decision to emit a proof depend on private data. Reject
    /// conservatively even when the buses differ or payloads are public.
    pub(crate) fn check_lookup_privacy(&self) -> Result<(), Reason> {
        if !SC::Pcs::ZK {
            return Ok(());
        }
        let mut global_instances = self.lookups.iter().filter(|lookups| {
            lookups
                .iter()
                .any(|lookup| matches!(lookup.kind, Kind::Global(_)))
        });
        if global_instances.nth(1).is_some() {
            return Err(Reason::UnmaskedLookupTerminals);
        }
        Ok(())
    }

    /// Create [`CommonData`] with no preprocessed columns or lookups.
    ///
    /// Use this when none of your [`Air`] implementations have preprocessed columns or lookups.
    pub fn empty(num_instances: usize) -> Self {
        let lookups = vec![Lookups::default(); num_instances];
        Self {
            preprocessed: None,
            lookups,
        }
    }
}

impl<SC: SGC> ProverOnlyData<SC> {
    /// Create empty [`ProverOnlyData`] with no preprocessed prover data.
    pub const fn empty() -> Self {
        Self {
            preprocessed_prover_data: None,
        }
    }
}

impl<SC: SGC> ProverData<SC> {
    /// Create [`ProverData`] with no preprocessed columns or lookups.
    ///
    /// Use this when none of your [`Air`] implementations have preprocessed columns or lookups.
    pub fn empty(num_instances: usize) -> Self {
        Self {
            common: CommonData::empty(num_instances),
            prover_only: ProverOnlyData::empty(),
        }
    }
}

fn extended_trace_bits(
    heights: impl Iterator<Item = usize>,
    is_zk: usize,
) -> Result<Vec<usize>, Reason> {
    heights
        .enumerate()
        .map(|(air, height)| {
            if !height.is_power_of_two() {
                return Err(Reason::InvalidTraceHeight { air });
            }
            log2_strict_usize(height)
                .checked_add(is_zk)
                .ok_or(Reason::InvalidTraceHeight { air })
        })
        .collect()
}

impl<SC> ProverData<SC>
where
    SC: SGC,
    Challenge<SC>: BasedVectorSpace<Val<SC>>,
{
    /// Build [`ProverData`] directly from STARK instances.
    ///
    /// This automatically:
    /// - Derives trace degrees from trace heights
    /// - Computes extended degrees (base + ZK padding)
    /// - Sets up preprocessed columns for [`Air`] implementations that define them, committing
    ///   to them in a single global [`Pcs`] commitment.
    /// - Deduces symbolic lookups from the STARKs
    ///
    /// This is a convenience function mainly used for tests.
    pub fn from_instances<A>(
        config: &SC,
        instances: &[StarkInstance<'_, SC, A>],
    ) -> Result<Self, ProvingError<PcsProverError<SC>>>
    where
        SymbolicExpressionExt<Val<SC>, SC::Challenge>: Algebra<SC::Challenge>,
        A: Air<InteractionSymbolicBuilder<Val<SC>, SC::Challenge>> + Clone,
    {
        let log_ext_degrees =
            extended_trace_bits(instances.iter().map(|i| i.trace.height()), config.is_zk())?;
        let airs: Vec<A> = instances.iter().map(|i| i.air.clone()).collect();
        Self::from_airs_and_degrees(config, &airs, &log_ext_degrees)
    }

    /// Build [`ProverData`] from guarded STARK instances without copying or exposing their
    /// execution traces.
    ///
    /// This derives only the trace heights and AIR metadata. The guarded matrices remain owned by
    /// their instances until [`crate::prove_batch_guarded_inputs`] consumes them.
    #[cfg(feature = "secret-memory")]
    pub fn from_guarded_instances<A>(
        config: &SC,
        instances: &[GuardedStarkInstance<'_, SC, A>],
    ) -> Result<Self, ProvingError<PcsProverError<SC>>>
    where
        SymbolicExpressionExt<Val<SC>, SC::Challenge>: Algebra<SC::Challenge>,
        A: Air<InteractionSymbolicBuilder<Val<SC>, SC::Challenge>> + Clone,
        Val<SC>: zeroize::Zeroize,
    {
        let log_ext_degrees = extended_trace_bits(
            instances.iter().map(GuardedStarkInstance::trace_height),
            config.is_zk(),
        )?;
        let airs: Vec<A> = instances
            .iter()
            .map(|instance| instance.air.clone())
            .collect();
        Self::from_airs_and_degrees(config, &airs, &log_ext_degrees)
    }

    /// Build [`ProverData`] from [`Air`] implementations and their extended trace degree bits.
    ///
    /// # Arguments
    ///
    /// * `trace_ext_degree_bits` - Log2 of extended trace degrees (including ZK padding)
    ///
    /// # Returns
    ///
    /// Prover data containing the global preprocessed commitment (if at least
    /// one [`Air`] defines preprocessed columns) and the PCS prover data.
    pub fn from_airs_and_degrees<A>(
        config: &SC,
        airs: &[A],
        trace_ext_degree_bits: &[usize],
    ) -> Result<Self, ProvingError<PcsProverError<SC>>>
    where
        SymbolicExpressionExt<Val<SC>, SC::Challenge>: Algebra<SC::Challenge>,
        A: Air<InteractionSymbolicBuilder<Val<SC>, SC::Challenge>>,
    {
        Self::from_airs_and_degrees_with_lookup_budgets(
            config,
            airs,
            trace_ext_degree_bits,
            &vec![0; airs.len()],
            // With no overrides the free packing budget preserves the quotient size.
            usize::MAX,
        )
    }

    /// As [`Self::from_airs_and_degrees`], but each AIR may specify a lookup-packing budget
    /// floor: `pack_same_bus` is called with `max(free_budget, lookup_budget_overrides[i])`
    /// instead of only the free (quotient-chunk-preserving) budget. A `0` override reproduces
    /// [`Self::from_airs_and_degrees`] exactly. A caller raising an override past the free
    /// ceiling deliberately spends more quotient chunks on that instance to commit fewer aux
    /// columns.
    ///
    /// # Arguments
    ///
    /// * `lookup_budget_overrides` - Per-AIR fraction-pin degree floors; one entry per AIR.
    /// * `log_blowup` - The PCS's `log_blowup`. A rate-`2^-log_blowup` low-degree test only
    ///   certifies degree `< |domain| * 2^-log_blowup`, so a quotient split into more than
    ///   `2^log_blowup` chunks asks FRI to certify a degree it has no rate budget for. Any
    ///   instance whose override raises the chunk count past that ceiling is rejected.
    ///
    /// # Errors
    ///
    /// Rejects invalid counts, domains, preprocessing, lookup declarations and
    /// packing budgets before sending any matrices to the PCS.
    pub fn from_airs_and_degrees_with_lookup_budgets<A>(
        config: &SC,
        airs: &[A],
        trace_ext_degree_bits: &[usize],
        lookup_budget_overrides: &[usize],
        log_blowup: usize,
    ) -> Result<Self, ProvingError<PcsProverError<SC>>>
    where
        SymbolicExpressionExt<Val<SC>, SC::Challenge>: Algebra<SC::Challenge>,
        A: Air<InteractionSymbolicBuilder<Val<SC>, SC::Challenge>>,
    {
        if airs.len() != trace_ext_degree_bits.len() || airs.len() != lookup_budget_overrides.len()
        {
            return Err(Reason::InputCountMismatch.into());
        }
        if airs.is_empty() {
            return Err(ProvingError::EmptyBatch);
        }

        let pcs = config.pcs();
        let is_zk = config.is_zk();

        let mut instances_meta: Vec<Option<PreprocessedInstanceMeta>> =
            Vec::with_capacity(airs.len());
        let mut matrix_to_instance: Vec<usize> = Vec::new();
        let mut domains_and_traces: Vec<(Domain<SC>, _)> = Vec::new();

        let mut degrees = Vec::with_capacity(airs.len());
        for (air, &bits) in trace_ext_degree_bits.iter().enumerate() {
            let invalid = Reason::InvalidTraceHeight { air };
            let (base_bits, extended) = validate_degree_bits(
                Some(air),
                bits,
                is_zk,
                pcs.log_min_trace_height(),
                pcs.log_max_trace_height(),
            )
            .map_err(|_| invalid)?;
            degrees.push((checked_pow2(base_bits).ok_or(invalid)?, extended));
        }

        for (i, (air, &(degree, ext_degree))) in airs.iter().zip(&degrees).enumerate() {
            let width = air.preprocessed_width();
            let invalid = Reason::InvalidPreprocessing { air: i };
            let Some(preprocessed) = air.preprocessed_trace() else {
                if width != 0 {
                    return Err(invalid.into());
                }
                instances_meta.push(None);
                continue;
            };
            if preprocessed.width() != width
                || degree.checked_mul(width) != Some(preprocessed.values.len())
            {
                return Err(invalid.into());
            }
            if width == 0 {
                instances_meta.push(None);
                continue;
            }
            let domain = pcs.natural_domain_for_degree(ext_degree);
            let matrix_index = domains_and_traces.len();
            domains_and_traces.push((domain, preprocessed));
            matrix_to_instance.push(i);
            instances_meta.push(Some(PreprocessedInstanceMeta {
                matrix_index,
                width,
                degree_bits: trace_ext_degree_bits[i],
            }));
        }

        // Build each AIR's lookups, then fold same-bus globals into shared columns.
        //
        // The budget is the largest fraction-pin degree that keeps the quotient
        // chunk count fixed, so folding only removes columns, never adds work.
        // An AIR with no spare degree gets a budget that folds nothing.
        // Prover and verifier fold deterministically, so the layout needs no exchange.
        let lookup_gadget = LogUpGadget::new();
        let mut lookups = airs
            .iter()
            .enumerate()
            .map(|(index, air)| {
                Lookups::<Val<SC>>::from_air::<SC::Challenge, A>(air)
                    .map_err(|_| Reason::InvalidLookup { air: index })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Validate all buses before packing. Even separately declared tuples
        // can share a bus, including exclusive branches and other AIRs.
        p3_lookup::check_bus_widths(&lookups).map_err(|_| Reason::BusWidthMismatch)?;
        for (i, slot) in lookups.iter_mut().enumerate() {
            let air = &airs[i];
            let domain = pcs.natural_domain_for_degree(degrees[i].0);
            let override_budget = lookup_budget_overrides[i];
            let quotient_bits = |entries: &Lookups<Val<SC>>| {
                get_log_num_quotient_chunks_for_domain::<_, SC::Challenge, A, _>(
                    air,
                    AirLayout::from_air(air),
                    domain,
                    entries,
                    is_zk,
                    &lookup_gadget,
                )
            };
            let log_chunks = quotient_bits(slot);
            // A fraction-pin degree d fits when d + is_zk - 1 <= 2^log_chunks.
            let invalid = Reason::InvalidQuotientSize { air: i };
            let free_budget = checked_pow2(log_chunks)
                .and_then(|chunks| chunks.checked_add(1))
                .and_then(|limit| limit.checked_sub(is_zk))
                .ok_or(invalid)?;
            let unpacked = core::mem::take(slot);
            *slot =
                unpacked.pack_same_bus_with_degree(free_budget.max(override_budget), |lookup| {
                    lookup_gadget.constraint_degree_with_transition(
                        lookup,
                        domain.transition_degree_multiple(),
                    )
                });
            if override_budget > free_budget {
                // The committed chunk count includes the ZK extension. A
                // larger count than the rate permits cannot be certified.
                let committed_bits = quotient_bits(slot).checked_add(is_zk).ok_or(invalid)?;
                if committed_bits > log_blowup {
                    return Err(Reason::LookupBudgetExceeded { air: i }.into());
                }
            } else if cfg!(debug_assertions) && quotient_bits(slot) != log_chunks {
                return Err(invalid.into());
            }
        }

        let (preprocessed, preprocessed_prover_data) = if domains_and_traces.is_empty() {
            (None, None)
        } else {
            let (commitment, prover_data) =
                pcs.commit_preprocessing(domains_and_traces)
                    .map_err(|source| ProvingError::Pcs {
                        phase: "preprocessing commitment",
                        source,
                    })?;
            (
                Some(GlobalPreprocessed {
                    commitment,
                    instances: instances_meta,
                    matrix_to_instance,
                }),
                Some(prover_data),
            )
        };

        Ok(Self {
            common: CommonData {
                preprocessed,
                lookups,
            },
            prover_only: ProverOnlyData {
                preprocessed_prover_data,
            },
        })
    }
}
