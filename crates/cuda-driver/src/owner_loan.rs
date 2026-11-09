//! Bookkeeping of the loan of the twelve resident QSA owners (`OriginalVerifyQsaJournal::lend` / `take_back`).
//!
//! A captured window graph holds the device and mapped-host addresses of the owners' buffers. The journal that the
//! graphs retain may hand the owners back to the prompt executor between two requests, without dropping the graphs, but
//! only on one condition: what returns is the same set of buffers at the same addresses. The loan records a fingerprint
//! of those addresses when it lends and compares it when the owners come back. Any difference - or any later use of a
//! failed loan - is final: the journal is failed and the graph set that retains it must be retired, never replayed.
//! This module is the pure state machine; the journal supplies the fingerprints.

/// Why a loan step was refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LoanError {
    /// The owners are already out.
    AlreadyLent,
    /// The owners are home: nothing to take back.
    NotLent,
    /// The returned owners are not the lent ones (an address changed, or the fingerprint could not be taken).
    Changed,
    /// An earlier step failed the loan for good.
    Failed,
}

#[derive(Debug)]
enum State<F> {
    Home,
    Lent(F),
    Failed,
}

/// Home, lent with the fingerprint of the owners that left, or failed.
#[derive(Debug)]
pub(crate) struct OwnerLoan<F> {
    state: State<F>,
}

impl<F: PartialEq> OwnerLoan<F> {
    pub(crate) fn new() -> Self {
        Self { state: State::Home }
    }

    pub(crate) fn is_lent(&self) -> bool {
        matches!(self.state, State::Lent(_))
    }

    #[cfg(test)]
    pub(crate) fn is_failed(&self) -> bool {
        matches!(self.state, State::Failed)
    }

    /// The owners leave with `fingerprint`.
    pub(crate) fn lend(&mut self, fingerprint: F) -> Result<(), LoanError> {
        match self.state {
            State::Home => {
                self.state = State::Lent(fingerprint);
                Ok(())
            }
            State::Lent(_) => Err(LoanError::AlreadyLent),
            State::Failed => Err(LoanError::Failed),
        }
    }

    /// The owners are about to return; `now` is the fingerprint of the ones that come back (`None`: it could not be
    /// taken). Equal: the loan ends. Anything else fails it for good.
    pub(crate) fn take_back(&mut self, now: Option<F>) -> Result<(), LoanError> {
        match &self.state {
            State::Home => Err(LoanError::NotLent),
            State::Failed => Err(LoanError::Failed),
            State::Lent(lent) if now.as_ref() == Some(lent) => {
                self.state = State::Home;
                Ok(())
            }
            State::Lent(_) => {
                self.state = State::Failed;
                Err(LoanError::Changed)
            }
        }
    }

    /// Fail the loan (the journal itself failed).
    pub(crate) fn fail(&mut self) {
        self.state = State::Failed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owners_that_come_back_at_the_same_addresses_end_the_loan() {
        let mut loan = OwnerLoan::new();
        assert!(!loan.is_lent());
        loan.lend([1u64, 2, 3]).unwrap();
        assert!(loan.is_lent());
        loan.take_back(Some([1, 2, 3])).unwrap();
        assert!(!loan.is_lent() && !loan.is_failed());
        loan.lend([1, 2, 3]).unwrap();
    }

    #[test]
    fn a_changed_address_or_a_missing_fingerprint_fails_the_loan_for_good() {
        for now in [Some([1u64, 2, 4]), None] {
            let mut loan = OwnerLoan::new();
            loan.lend([1u64, 2, 3]).unwrap();
            assert_eq!(loan.take_back(now), Err(LoanError::Changed));
            assert!(loan.is_failed());
            assert_eq!(loan.lend([1, 2, 3]), Err(LoanError::Failed));
            assert_eq!(loan.take_back(Some([1, 2, 3])), Err(LoanError::Failed));
        }
    }

    #[test]
    fn the_steps_out_of_order_are_refused_and_change_nothing() {
        let mut loan = OwnerLoan::new();
        assert_eq!(loan.take_back(Some(7u32)), Err(LoanError::NotLent));
        loan.lend(7).unwrap();
        assert_eq!(loan.lend(7), Err(LoanError::AlreadyLent));
        assert!(loan.is_lent() && !loan.is_failed());
        loan.take_back(Some(7)).unwrap();
        loan.fail();
        assert!(loan.is_failed());
    }
}
