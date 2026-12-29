# Table 1: Analytical Design-Space Down-Selection Matrix (Methods 1–14)

| ID | Architecture | Class | Calm $V_{\max}$ (m/s) | 8 m/s Crosswind $V_{\max}$ (m/s) | Key Physical Metric | Primary Limiting Mechanism | Tier 1 |
| :-: | :--- | :--- | :-: | :-: | :--- | :--- | :-: |
| 1 | Side-by-Side Spiraling Ballistic Projectile | Side-by-Side (Free Flight) | 40.0 | 28.8 | Drift>0.25 m above 40.0 m/s (t=0.20 s) | Slipstream crossflow AoA, Magnus/gyroscopic yaw drift, high catch-bay G | No |
| 2 | Side-by-Side Temporary Tether & Trolley | Side-by-Side (Flexible Link) | 41.1 | 34.3 | q=551/2205/3920 Pa @ 30/60/80 m/s | V^2 drag blowback, VIV cable flutter, inertial swing & snap chassis pull | No |
| 3 | Roof-Mounted Multi-DOF Robotic Arm | Side-by-Side (Rigid Articulated) | 43.7 | 35.0 | M_root=450 N*m @ 43.7 m/s | V^2 link drag, joint torque/velocity saturation, roof overturning moment | No |
| 4 | Side-by-Side Fixed-Wing Mini UAV | Side-by-Side (Free-Flying UAV) | 33.5 | 24.0 | W/S=238 N/m^2, V_stall=17.3 m/s | Speed-delta capture breaks platoon sync; bluff-body wake shear vortices | No |
| 5 | Side-by-Side Rotating-Wing Mini UAV | Side-by-Side (Free-Flying UAV) | 22.0 | 16.0 | Max tilt ~35 deg, AUW ~9.5 kg | Retreating-blade stall, parasite drag saturation, shear flip-over torque | No |
| 6 | Side-by-Side Interlocking Gullwing & Chute | Side-by-Side (Rigid/Semi-Rigid) | 26.0 | 20.0 | Bernoulli suction ~2.3 kN @ 35 m/s | Kinematic 6-DOF over-constraint (10-14 Hz wheel-hop), Bernoulli suction shear | No |
| 7 | Inline Fore-to-Aft Trailing Drogue Tether | Inline (Flexible Wake Tether) | 34.0 | 25.0 | Wake turbulence intensity >25%, snap load >2.5x static | Wake vortex cable whipping, oscillation modes, capture/release snap loads | No |
| 8 | Inline Railroad Knuckle Coupler | Inline (Rigid Mechanical Hitch) | 30.0 | 26.0 | 0.05 g braking delta -> 981 N compression | Buff-and-draft hitch shock & compressive yaw buckling (jackknife) | No |
| 9 | Inline Tethered Steerable Kite | Inline (Aerodynamic Tethered) | 31.0 | 21.0 | Slack-tether authority loss in shifted wake | Turbulent wake lift collapse, slack-tether transients, crosswind wake shift | No |
| 10 | Front-Fascia Venturi Air-Funnel Chute | Inline (Passive Duct — Infeasible) | 0.0 | 0.0 | Stagnation spill; passive net thrust < centrifugal friction | Violates passive incompressible duct continuity without active sabot kicker | No |
| 11 | Stationary Roadside Launcher to Moving Bed | Ground-to-Vehicle (High Delta-V) | 17.2 | 15.4 | KE=4593 J @ 45 m/s (>100 g if s<1 m; 28.0 m/s @ 50 g) | Severe 0.5*m*V^2 relative kinetic energy & impractical highway launch rail | No |
| 12 | Front-Hinged Aerodynamic Oar Pivoting Boom | Side-by-Side (Cantilevered Boom) | 54.0 | 42.1 | Yaw moment ~600 N*m @ 54.0 m/s (2.4 m arm) | Offset V^2 drag asymmetric yaw torque & cantilevered aeroelastic flutter | No |
| 14 | Inline Trapped-Wake Linear-Motor Handoff | Inline (Non-Contact Wake Cavity) | 54.0 | 36.0 | t=0.20 s, drop=0.20 m, <6 g catch | Crosswind (8 m/s) tilts recirculation cavity; free parcel exposed to shear | No |
| 13 | Inline Compliant Telescoping Pneumatic Flying Boom | Inline (Enclosed Compliant Boom) | 75.0 | 72.0 | 304 N net (6.83 g), 12.94 m/s, 0.39 s, 380 J, 0.017 g recoil | Isolated for Tier 1: chassis aero lift/tires, close-gap abort, 13A/13B binding | **YES** |
