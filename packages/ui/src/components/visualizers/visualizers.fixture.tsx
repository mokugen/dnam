import { AlgAdaaVisualizer } from "./AlgAdaaVisualizer.js";
import { ClampAuditVisualizer } from "./ClampAuditVisualizer.js";
import { ControlBusVisualizer } from "./ControlBusVisualizer.js";
import { KroneckerResumeVisualizer } from "./KroneckerResumeVisualizer.js";
import { OpTTransportVisualizer } from "./OpTTransportVisualizer.js";
import { ParaLruPoleVisualizer } from "./ParaLruPoleVisualizer.js";
import { TrainerTelemetryVisualizer } from "./TrainerTelemetryVisualizer.js";
import { ZohRescalerVisualizer } from "./ZohRescalerVisualizer.js";

export default {
  "1. Op-N: AlgADAA1 Bounded Saturator": <AlgAdaaVisualizer />,
  "2. Op-N: Log-Polar ParaLRU Pole Trajectory": <ParaLruPoleVisualizer />,
  "3. Op-T: Time-Varying Transport Crossfade": <OpTTransportVisualizer />,
  "4. AFARS Control Bus: Möbius Padé-[1/1] & 3 kHz LFO": <ControlBusVisualizer />,
  "5. Capture Vault: Surrogate Delay & STAT/GRAS": <KroneckerResumeVisualizer />,
  "6. Stability Registry: Mahalanobis Trust Region": <ClampAuditVisualizer />,
  "7. Container: Continuous-Time ZOH Rescaler": <ZohRescalerVisualizer />,
  "8. Trainer Internals: Q20 ERBlet & modal_poles_q8[16] Telemetry": <TrainerTelemetryVisualizer />,
};
