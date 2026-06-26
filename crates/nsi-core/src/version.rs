//! Versioning for the NSI waist.
//!
//! Every stream and descriptor carries a `(domain: u16, opset: u16)` tag (the
//! ONNX opset model). Producer and consumer negotiate the minimum compatible
//! version at [`open`](crate::device::NeuralDevice::open); a mismatch is a
//! **hard, explicit error** ([`crate::error::NsiError::VersionMismatch`]).
//! Producer/consumer version skew is the #1 deployment failure, so versioning
//! is part of the locked core from day one.

/// The `header_version` byte written into every [`AcquisitionFrame`] and
/// [`StimulationCommand`] header by this spec revision.
///
/// [`AcquisitionFrame`]: crate::frame::AcquisitionFrame
/// [`StimulationCommand`]: crate::stim::StimulationCommand
pub const HEADER_VERSION_V0: u8 = 0;

/// The opset domain reserved for the core NSI waist primitives.
///
/// Vendor extensions use their own, namespaced domains (see [`Version`]).
pub const CORE_DOMAIN: u16 = 0;

/// The core opset shipped by this spec revision.
pub const CORE_OPSET_V0: u16 = 0;

/// A `(domain, opset)` version tag attached to streams and descriptors.
///
/// `domain` partitions the operator space (core vs. namespaced vendor
/// extensions); `opset` is a monotonically increasing revision *within* a
/// domain. Two versions are compatible only if their domains match and the
/// consumer's opset is `>=` the producer's required opset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Version {
    /// Operator-space partition (`0` = core; non-zero = namespaced extension).
    pub domain: u16,
    /// Revision within the domain (append-only, monotonically increasing).
    pub opset: u16,
}

impl Version {
    /// The core waist version shipped by this spec revision.
    pub const CORE_V0: Version = Version {
        domain: CORE_DOMAIN,
        opset: CORE_OPSET_V0,
    };

    /// Constructs a version tag.
    #[inline]
    #[must_use]
    pub const fn new(domain: u16, opset: u16) -> Self {
        Self { domain, opset }
    }

    /// Returns `true` if a consumer at `self` can speak to a producer that
    /// requires `required`.
    ///
    /// Compatibility holds iff the domains match and the consumer's opset is at
    /// least the producer's required opset (newer consumers stay
    /// backward-compatible; older consumers reject newer producers).
    #[inline]
    #[must_use]
    pub const fn is_compatible_with(self, required: Version) -> bool {
        self.domain == required.domain && self.opset >= required.opset
    }
}

impl Default for Version {
    #[inline]
    fn default() -> Self {
        Self::CORE_V0
    }
}

impl core::fmt::Display for Version {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "(domain={}, opset={})", self.domain, self.opset)
    }
}

/// A namespaced vendor extension identifier (e.g. `maxwell.axon_tracking`).
///
/// Extensions live in vendor namespaces and follow the
/// `ext → EXT → ARB → core` promotion ladder: promotion to core happens only
/// when at least two independent vendors implement a feature.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExtId {
    /// Vendor namespace, e.g. `"maxwell"`.
    pub namespace: String,
    /// Feature name within the namespace, e.g. `"axon_tracking"`.
    pub name: String,
    /// Extension revision.
    pub version: Version,
}

impl core::fmt::Display for ExtId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}.{} {}", self.namespace, self.name, self.version)
    }
}
