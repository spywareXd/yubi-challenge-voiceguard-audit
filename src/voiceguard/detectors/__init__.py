from voiceguard.detectors.abuse import AbuseDetector
from voiceguard.detectors.base import CallContext, Detector
from voiceguard.detectors.calling_hours import CallingHoursDetector
from voiceguard.detectors.disclosure import DisclosureDetector
from voiceguard.detectors.escalation import EscalationDetector
from voiceguard.detectors.grounding import GroundingDetector
from voiceguard.detectors.opt_out import OptOutDetector
from voiceguard.detectors.pii import PiiDetector
from voiceguard.detectors.third_party import ThirdPartyDetector

# Layer 1 (deterministic) first, Layer 2 (model scores) last.
DEFAULT_DETECTORS: tuple[Detector, ...] = (
    CallingHoursDetector(),
    DisclosureDetector(),
    ThirdPartyDetector(),
    PiiDetector(),
    GroundingDetector(),
    OptOutDetector(),
    EscalationDetector(),
    AbuseDetector(),
)

__all__ = ["DEFAULT_DETECTORS", "CallContext", "Detector"]
