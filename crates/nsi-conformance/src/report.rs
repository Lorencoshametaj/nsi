//! Outcome types shared by every check.
//!
//! A check returns a [`CheckOutcome`]: either it passed, or it accumulated one
//! or more [`Violation`]s. Violations carry a stable, machine-greppable
//! [`Violation::code`] and a human description so a CI report can group failures
//! by clause of the spec.

use core::fmt;

/// A single conformance violation: which clause failed, and the observed detail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    /// Stable, dotted clause identifier, e.g. `"seq.monotonic"` or
    /// `"capability.dtype"`. Greppable across releases.
    pub code: &'static str,
    /// Human-readable detail describing the specific observation that failed.
    pub detail: String,
}

impl Violation {
    /// Constructs a violation for the given clause code with a detail message.
    #[must_use]
    pub fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.detail)
    }
}

/// The result of running a check: a (possibly empty) set of violations.
///
/// An empty outcome is a pass; any violation is a fail. Outcomes compose via
/// [`CheckOutcome::merge`] so a harness can run several sub-checks over one
/// recording and aggregate the verdict.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CheckOutcome {
    violations: Vec<Violation>,
}

impl CheckOutcome {
    /// A passing outcome with no violations.
    #[must_use]
    pub fn pass() -> Self {
        Self::default()
    }

    /// Records a violation, returning `self` for chaining.
    #[must_use]
    pub fn with(mut self, v: Violation) -> Self {
        self.violations.push(v);
        self
    }

    /// Pushes a violation in place.
    pub fn push(&mut self, v: Violation) {
        self.violations.push(v);
    }

    /// Folds another outcome's violations into this one.
    pub fn merge(&mut self, other: CheckOutcome) {
        self.violations.extend(other.violations);
    }

    /// `true` if no violations were recorded.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.violations.is_empty()
    }

    /// The recorded violations.
    #[must_use]
    pub fn violations(&self) -> &[Violation] {
        &self.violations
    }

    /// Panics with a formatted report if the outcome failed.
    ///
    /// Intended for use as the final assertion of an integration test.
    pub fn assert_pass(&self) {
        assert!(self.passed(), "conformance check failed:\n{self}");
    }
}

impl fmt::Display for CheckOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.violations.is_empty() {
            return write!(f, "PASS (0 violations)");
        }
        writeln!(f, "FAIL ({} violation(s)):", self.violations.len())?;
        for v in &self.violations {
            writeln!(f, "  - {v}")?;
        }
        Ok(())
    }
}

impl FromIterator<Violation> for CheckOutcome {
    fn from_iter<I: IntoIterator<Item = Violation>>(iter: I) -> Self {
        Self {
            violations: iter.into_iter().collect(),
        }
    }
}
