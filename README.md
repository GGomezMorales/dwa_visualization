# Dynamic Window Approach (DWA) — reactive local navigation for mobile robots

<img width="1560" height="756" alt="out" src="https://github.com/user-attachments/assets/d6b830ff-eb23-428c-8e8e-d5366f91e735" />

A modular, vectorized and heavily documented implementation of the DWA
algorithm proposed in:

> D. Fox, W. Burgard, S. Thrun (1997),
> *"The Dynamic Window Approach to Collision Avoidance"*,
> IEEE Robotics & Automation Magazine, 4(1):23–33.

The demo animates a robot threading an S-shaped course between two staggered
walls, side by side with a live view of the (v, ω) velocity space being
evaluated by the algorithm.

## Usage

```bash
python dwa_navigation.py                 # live animation (needs a display)
python dwa_navigation.py --save out.gif  # render the animation to a GIF
python dwa_navigation.py --frames 300    # maximum number of frames
python -m dwa                            # equivalent entry point
```

Dependencies: `numpy`, `matplotlib` (matplotlib only for the visualization).

Tests: `python -m pytest tests/` — includes a regression test that verifies
the refactored pipeline reproduces the original trajectory step by step.

## Architecture

The package follows a Clean Architecture layering: dependencies point only
inward, and the planning core is pure NumPy — no matplotlib, no argparse —
so it can be dropped into a ROS 2 node (or any other framework) unchanged.

```
dwa/
├── core/                  # PURE planning core (NumPy only)
│   ├── config.py          #   RobotLimits, DWAConfig (frozen dataclasses)
│   ├── types.py           #   RobotState, VelocityCommand, DynamicWindow, DWAResult
│   ├── kinematics.py      #   unicycle step + vectorized arc rollout (Eq. 1-2, 7, 9)
│   ├── clearance.py       #   dist(v, ω) along every arc
│   ├── objectives.py      #   heading / clearance / velocity costs (Eq. 13)
│   └── planner.py         #   DWAPlanner: V_a, V_d, optimization, recovery
├── interfaces.py          # Protocols: LocalPlanner, GlobalPathPlanner, LocalGoalStrategy
├── global_planning/       # A* over an inflated occupancy grid + carrot following
├── navigator.py           # Navigator use case: route + carrot + local planner
├── simulation/            # headless control loop -> FrameSnapshot stream
├── visualization/         # matplotlib adapter (the only layer importing matplotlib)
├── scenarios.py           # demo scenarios
└── cli.py                 # argparse + composition root (wires the concretes)
```

**Integrating with ROS 2**: write a node that mirrors `dwa/cli.py`'s
`build_simulation()` wiring — construct `RobotLimits`/`DWAConfig` from ROS
parameters, build a `Navigator`, then in the control-loop callback convert
odometry/scan messages to `RobotState` and an `(M, 2)` obstacle array, call
`navigator.decide(state, obstacles)` and publish `decision.command` as a
`Twist`. The `DWAResult.debug` payload (arcs, masks, objective map) is
optional introspection data, e.g. for RViz markers.

---

## Theory

### 1. Robot kinematics (unicycle / synchro-drive model)

The robot state is **q = (x, y, θ)** where (x, y) is the position in the
plane and θ the orientation. The command is the pair **u = (v, ω)**
(linear, angular velocity). The non-holonomic constraint "linear velocity
always points along θ" gives the motion equations (Eq. 1-2 of the paper):

```
ẋ = v·cos θ ,     ẏ = v·sin θ ,     θ̇ = ω .
```

Assuming constant velocity over a short interval Δt (the paper's central
hypothesis), the trajectory is a **circular arc** of radius r = v/ω. Its
closed form (Eq. 7 and 9) is, for ω ≠ 0:

```
x(t) = x₀ + (v/ω)·[ sin(θ₀+ω·t) − sin θ₀ ]
y(t) = y₀ − (v/ω)·[ cos(θ₀+ω·t) − cos θ₀ ]
```

and a straight line if ω = 0. These arcs are the geometric basis over which
commands are searched: the WHOLE local-planning problem reduces to choosing
one pair (v, ω), i.e. one curvature.

### 2. Search space in velocities (V_r = V_s ∩ V_a ∩ V_d)

Instead of searching position space, DWA searches directly in the 2-D
velocity space (v, ω), pruned in three steps:

- **V_s — possible velocities** (mechanical limits):
  v ∈ [v_min, v_max], ω ∈ [−ω_max, ω_max].

- **V_a — admissible velocities** (Eq. 14). A pair (v, ω) is admissible if
  the robot can STOP before hitting the closest obstacle on that curvature,
  given the braking decelerations v̇_b, ω̇_b:

  ```
  V_a = { (v,ω) :  v ≤ √(2·dist(v,ω)·v̇_b)  ∧  |ω| ≤ √(2·dist(v,ω)·ω̇_b) }
  ```

  where dist(v,ω) is the free distance to the closest obstacle along the arc.
  (This follows from uniform braking: the stopping distance from v with
  deceleration v̇_b is v²/(2·v̇_b) ≤ dist.)

- **V_d — the dynamic window** (Eq. 15). Only the velocities reachable from
  the current velocity (v_a, ω_a) within one interval Δt, given the motor's
  maximum accelerations v̇, ω̇:

  ```
  V_d = { (v,ω) :  v ∈ [v_a − v̇·Δt , v_a + v̇·Δt]  ∧
                   ω ∈ [ω_a − ω̇·Δt , ω_a + ω̇·Δt] }
  ```

  A rectangle CENTERED on the current velocity. This is where the algorithm
  "respects inertia": it cannot request velocity changes the hardware cannot
  execute within one cycle.

The resulting space is the intersection **V_r = V_s ∩ V_a ∩ V_d** (Eq. 16).

### 3. Optimization — objective function (Eq. 13)

Over V_r, the pair (v, ω) that MAXIMIZES the objective is chosen:

```
G(v,ω) = σ( α·heading(v,ω) + β·dist(v,ω) + γ·vel(v,ω) )
```

with three terms normalized to [0,1] that trade off three conflicting desires:

- **heading(v,ω)** — alignment with the goal: measures 180−|Δθ|, with Δθ the
  angle to the goal from the position PREDICTED at the end of the arc.
  Maximal when the robot points straight at the goal.
- **dist(v,ω)** — clearance: distance to the closest obstacle on the
  curvature. The closer the obstacle, the lower the value.
- **vel(v,ω)** — forward velocity = v. Favors moving fast.

σ() is an optional smoothing (increases side clearance). This implementation
uses the version without σ. None of the three terms is dispensable: clearance
+ velocity alone make the robot wander without reaching the goal; heading
alone gets it stuck at the first obstacle. The combination produces robust,
elegant navigation.

Implementation note: maximizing G is implemented as minimizing an equivalent
unnormalized cost, `α·|Δθ| + β·(1/dist) + γ·(v_max − v)`, whose gradient stays
consistent even when the dynamic window is tiny (e.g. starting from rest) —
see `dwa/core/objectives.py`. Because the three raw costs live on different
scales, heading acts as a gentle pull while velocity and clearance dominate,
matching the tuning philosophy of reference DWA implementations.

### 4. Global layer: A* + carrot following

DWA is a LOCAL planner: its heading term chases a NEARBY goal. In a real
robot that local goal is a sub-goal from a global plan. Here an A* search
over an occupancy grid (with obstacles inflated by the robot radius) computes
a collision-free route, and DWA follows it via a "carrot" that slides ahead
of the robot along the route. DWA keeps its full role (dynamics + fine
reactive avoidance) while the global plan avoids the local minima of a
distant goal behind an obstacle.

A minimum-progress rule and a "rotate away" recovery behavior (paper §5.3)
prevent the robot from idling in front of obstacles.
