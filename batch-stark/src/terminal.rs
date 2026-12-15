// SPDX-FileCopyrightText: 2026 ReallyMe Technologies Limited
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Private per-proof LogUp state for binding bus sums after commitment.

use alloc::vec::Vec;

use p3_field::Field;
use p3_lookup::{LogUpGadget, LookupProtocol, LookupTerminal};
use p3_matrix::dense::RowMajorMatrix;
use p3_uni_stark::LookupMaskErrorReason as Reason;
use secrecy::{ExposeSecret, ExposeSecretMut, SecretSlice};
use zeroize::{DefaultIsZeroes, Zeroizing};

/// Each slot belongs to one AIR instance. Its two field elements stay in
/// zeroizing storage until the permutation commitment fixes the challenge.
#[derive(Clone, Copy)]
struct Slot<F: Field> {
    offset: F,
    sum: F,
    participates: bool,
    recorded: bool,
}

// A field's Default need not be zero, so the erasure value is explicit.
impl<F: Field> Default for Slot<F> {
    fn default() -> Self {
        Self {
            offset: F::ZERO,
            sum: F::ZERO,
            participates: false,
            recorded: false,
        }
    }
}

impl<F: Field> DefaultIsZeroes for Slot<F> {}

pub(crate) struct TerminalMasks<F: Field> {
    slots: SecretSlice<Slot<F>>,
    hiding: bool,
}

impl<F: Field> TerminalMasks<F> {
    /// Draw independent offsets for all but the last participating instance.
    /// Its offset cancels the others. With just one participant the verifier
    /// requires its sole terminal to be zero, so no random offset is needed.
    pub(crate) fn new(
        active: impl ExactSizeIterator<Item = bool>,
        hiding: bool,
        mut draw: impl FnMut() -> Option<F>,
    ) -> Result<Self, Reason> {
        let mut layout = Vec::new();
        layout
            .try_reserve_exact(active.len())
            .map_err(|_| Reason::AllocationFailed)?;
        layout.extend(active.map(|participates| Slot {
            participates,
            ..Slot::default()
        }));
        // Convert before sampling so no reallocation can copy a secret.
        let mut slots: SecretSlice<Slot<F>> = layout.into();
        if hiding {
            let mut participants = slots
                .expose_secret_mut()
                .iter_mut()
                .filter(|s| s.participates);
            if let Some(last) = participants.next_back() {
                for slot in participants {
                    slot.offset = draw().ok_or(Reason::RandomnessUnavailable)?;
                    last.offset -= slot.offset;
                }
            }
        }
        Ok(Self { slots, hiding })
    }

    /// A generated trace must be shifted exactly once before it is committed.
    pub(crate) fn record(
        &mut self,
        air: usize,
        trace: &mut RowMajorMatrix<F>,
        sum: LookupTerminal<F>,
    ) -> Result<(), Reason> {
        let slot = self
            .slots
            .expose_secret_mut()
            .get_mut(air)
            .ok_or(Reason::InvalidLayout)?;
        if !slot.participates || slot.recorded {
            return Err(Reason::InvalidLayout);
        }
        LogUpGadget::new()
            .offset_accumulator(trace, slot.offset)
            .map_err(|_| Reason::InvalidLayout)?;
        slot.sum = sum.0;
        slot.recorded = true;
        Ok(())
    }

    /// Consume private state after commitment. The challenge is shared by
    /// every instance, so the masks cancel in the verifier's sum.
    pub(crate) fn finish(
        self,
        gamma: Option<F>,
        challenges: &mut [Vec<F>],
    ) -> Result<Vec<Option<LookupTerminal<F>>>, Reason> {
        let slots = self.slots.expose_secret();
        if slots.len() != challenges.len()
            || gamma.is_some() != slots.iter().any(|s| s.participates)
        {
            return Err(Reason::InvalidLayout);
        }
        if gamma == Some(F::ZERO) {
            // Do not emit bare terminals on the zero-challenge event.
            return Err(Reason::ZeroChallenge);
        }
        let mut total = Zeroizing::new(Slot::<F>::default());
        for (slot, values) in slots.iter().zip(challenges.iter_mut()) {
            if slot.recorded != slot.participates || slot.participates == values.is_empty() {
                return Err(Reason::InvalidLayout);
            }
            if slot.participates {
                values
                    .try_reserve_exact(1)
                    .map_err(|_| Reason::AllocationFailed)?;
                total.sum += slot.sum;
            }
        }
        // Even an invalid witness must not leak its aggregate in a hiding proof.
        if self.hiding && !total.sum.is_zero() {
            return Err(Reason::Unbalanced);
        }
        let mut terminals = Vec::new();
        terminals
            .try_reserve_exact(slots.len())
            .map_err(|_| Reason::AllocationFailed)?;
        for (slot, values) in slots.iter().zip(challenges) {
            if slot.participates {
                let challenge = gamma.ok_or(Reason::InvalidLayout)?;
                values.push(challenge);
                let terminal = LogUpGadget::new().masked_terminal(
                    LookupTerminal(slot.sum),
                    slot.offset,
                    challenge,
                );
                terminals.push(Some(terminal));
            } else {
                terminals.push(None);
            }
        }
        Ok(terminals)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use p3_baby_bear::BabyBear as F;
    use p3_field::PrimeCharacteristicRing;

    use super::*;

    fn trace() -> RowMajorMatrix<F> {
        RowMajorMatrix::new(vec![F::ZERO, F::ONE, F::ONE, F::TWO], 2)
    }

    #[test]
    fn offsets_skip_inactive_instances_and_cancel() {
        let offset = F::from_u8(7);
        let gamma = F::from_u8(11);
        let mut draws = core::iter::once(offset);
        let mut masks =
            TerminalMasks::new([true, false, true].into_iter(), true, || draws.next()).unwrap();
        let mut first = trace();
        let mut last = trace();
        masks.record(0, &mut first, LookupTerminal(F::ONE)).unwrap();
        masks.record(2, &mut last, LookupTerminal(-F::ONE)).unwrap();
        assert_eq!(first.values, [offset, F::ONE, F::ONE + offset, F::TWO]);
        assert_eq!(last.values, [-offset, F::ONE, F::ONE - offset, F::TWO]);
        let pair = vec![F::ONE, F::TWO];
        let mut challenges = [pair.clone(), vec![], pair];
        let terminals = masks.finish(Some(gamma), &mut challenges).unwrap();
        let expected = F::ONE + offset * gamma;
        assert_eq!(terminals[0].unwrap().0, expected);
        assert!(terminals[1].is_none());
        assert_eq!(terminals[2].unwrap().0, -expected);
        assert_eq!(challenges[0], [F::ONE, F::TWO, gamma]);
        assert!(challenges[1].is_empty());
        assert_eq!(challenges[0], challenges[2]);
    }

    #[test]
    fn only_hiding_batches_with_multiple_participants_draw_masks() {
        assert!(matches!(
            TerminalMasks::<F>::new([true, true].into_iter(), true, || None),
            Err(Reason::RandomnessUnavailable)
        ));
        let mut draws = 0;
        for (active, hiding) in [
            ([true, false], true),
            ([false, false], true),
            ([true, true], false),
        ] {
            let mut masks = TerminalMasks::<F>::new(active.into_iter(), hiding, || {
                draws += 1;
                None
            })
            .unwrap();
            let mut challenges = [vec![], vec![]];
            for (index, participates) in active.into_iter().enumerate() {
                if participates {
                    let mut aux = trace();
                    masks
                        .record(index, &mut aux, LookupTerminal(F::ZERO))
                        .unwrap();
                    assert_eq!(aux.values, trace().values);
                    challenges[index] = vec![F::ONE, F::TWO];
                }
            }
            let gamma = active.contains(&true).then_some(F::ONE);
            let terminals = masks.finish(gamma, &mut challenges).unwrap();
            assert!(terminals.iter().flatten().all(|t| t.0 == F::ZERO));
        }
        assert_eq!(draws, 0);
    }

    #[test]
    fn rejects_inconsistent_traces_before_modifying_them() {
        let mut masks = TerminalMasks::<F>::new([true, false].into_iter(), true, || None).unwrap();
        let sum = LookupTerminal(F::ZERO);
        let mut aux = trace();
        for index in [1, usize::MAX] {
            assert_eq!(
                masks.record(index, &mut aux, sum),
                Err(Reason::InvalidLayout)
            );
        }
        for width in [0, 3] {
            aux.width = width;
            assert_eq!(masks.record(0, &mut aux, sum), Err(Reason::InvalidLayout));
        }
        aux.width = 2;
        masks.record(0, &mut aux, sum).unwrap();
        assert_eq!(masks.record(0, &mut aux, sum), Err(Reason::InvalidLayout));
        assert_eq!(aux.values, trace().values);
        assert!(matches!(
            masks.finish(Some(F::ONE), &mut []),
            Err(Reason::InvalidLayout)
        ));
        assert_eq!(
            LogUpGadget::new().num_permutation_challenges(usize::MAX),
            None
        );
    }

    #[test]
    fn invalid_witness_or_transcript_cannot_release_terminals() {
        for (sum, gamma, expected) in [
            (None, Some(F::ONE), Reason::InvalidLayout),
            (Some(F::ZERO), None, Reason::InvalidLayout),
            (Some(F::ZERO), Some(F::ZERO), Reason::ZeroChallenge),
            (Some(F::ONE), Some(F::ONE), Reason::Unbalanced),
        ] {
            let mut masks = TerminalMasks::<F>::new(core::iter::once(true), true, || None).unwrap();
            if let Some(sum) = sum {
                masks.record(0, &mut trace(), LookupTerminal(sum)).unwrap();
            }
            let mut challenges = [vec![F::ONE, F::TWO]];
            assert_eq!(masks.finish(gamma, &mut challenges).unwrap_err(), expected);
            assert_eq!(challenges[0], [F::ONE, F::TWO]);
        }
    }
}
