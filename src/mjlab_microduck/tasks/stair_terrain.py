"""Straight staircase terrain with wide treads (not the official alternating ladder).

The official Microduck climb skill uses an *alternating-tread ladder*: a 62°
face with 23.1 mm risers and 12 mm treads, where each foot must land on its own
narrow rung.  That is a completely different motor task from walking up a
domestic staircase.

This terrain is a normal straight run of steps -- like the reference photo:
each tread is deep enough that **both feet can stand on the same step**, so the
policy has to climb one level at a time instead of laddering.

Scaling is driven by the robot, not by human proportions:

  * root height at standing pose .... 0.120 m
  * lateral foot spread ............ 0.101 m
  * foot length .................... ~0.05 m

A human 17 cm / 29 cm stair scaled by height would give this robot a 2 mm
riser -- useless.  Riser and tread are therefore decoupled:

  * tread must be >= ~0.12 m or both feet cannot share a step (-> ladder again)
  * riser is the actual learning difficulty, ramped by the terrain curriculum

`difficulty` in [0, 1] interpolates the riser between `riser_range`, so the
curriculum table (`terrain_levels`) can start the robot on a shallow step and
raise it as it succeeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

RISER_MIN = 0.004
"""Step height the curriculum starts on (m).

4 mm is deliberately absurdly shallow: it is roughly a third of the foot
thickness, so a walking policy barely notices it.  From there the terrain
curriculum walks the height up in ten even rows to RISER_MAX.
"""

RISER_MAX = 0.024
"""Final step height (m).  Equal to the official Microduck ladder riser (23.1 mm),
which is the tallest rise this body has ever been shown to clear."""


@dataclass(kw_only=True)
class StairTerrainCfg(SubTerrainCfg):
  """Flat approach -> N identical steps -> top landing."""

  flat_length: float = 0.50
  """Approach platform before the first step (m)."""

  tread: float = 0.07
  """Depth of every step (m).

  Measured, not guessed -- with the v5 walking policy at 0.25 m/s the foot lands
  every ~130 mm, i.e. one full gait cycle covers about twice this tread.  So a
  tread of 70 mm means **one step advances exactly one stair**, which is the gait
  the task is supposed to learn.

  Foot collision box is 43.5 x 54.5 mm, so a 70 mm tread still lets the whole
  sole land on a step instead of hanging over the edge the way the official
  12 mm rungs force.
  """

  n_steps: int = 12
  """Number of steps.  12 x 24 mm = 288 mm of total climb (~2.4 body heights)."""

  riser_range: tuple[float, float] = (RISER_MIN, RISER_MAX)
  """Step height at difficulty 0 and difficulty 1 (m)."""

  landing_length: float = 0.25
  """Top landing depth, so the robot has somewhere to stop (m)."""

  thickness: float = 0.4
  """Block thickness below the surface (m). Steps are solid to the ground."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng  # deterministic staircase: same geometry for every tile
    d = float(np.clip(difficulty, 0.0, 1.0))
    riser = self.riser_range[0] + d * (self.riser_range[1] - self.riser_range[0])

    width = self.size[1]
    t = self.thickness
    total = self.flat_length + self.n_steps * self.tread + self.landing_length
    assert total <= self.size[0], (
      f"flat + steps + landing ({total:.3f}) exceeds terrain size[0] ({self.size[0]})"
    )

    body = spec.body("terrain")
    geoms = []

    # 1) approach platform, surface at z = 0
    flat = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.flat_length / 2.0, width / 2.0, t / 2.0),
      pos=(self.flat_length / 2.0, 0.0, -t / 2.0),
    )
    geoms.append(TerrainGeometry(geom=flat, color=(0.62, 0.62, 0.65, 1.0)))

    # 2) steps.  Each block reaches down to z = -t, so the underside is solid and
    #    nothing can slide into a cavity between two steps.
    for i in range(self.n_steps):
      top = (i + 1) * riser
      cz = (top - t) / 2.0
      cx = self.flat_length + (i + 0.5) * self.tread
      step = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(self.tread / 2.0, width / 2.0, (top + t) / 2.0),
        pos=(cx, 0.0, cz),
      )
      # alternate two wood tones so the steps read clearly in video
      shade = 0.86 if i % 2 == 0 else 0.80
      geoms.append(TerrainGeometry(geom=step, color=(shade, 0.74, 0.60, 1.0)))

    # 3) top landing, level with the last step
    top_z = self.n_steps * riser
    landing_cx = self.flat_length + self.n_steps * self.tread + self.landing_length / 2.0
    landing = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=(self.landing_length / 2.0, width / 2.0, (top_z + t) / 2.0),
      pos=(landing_cx, 0.0, (top_z - t) / 2.0),
    )
    geoms.append(TerrainGeometry(geom=landing, color=(0.70, 0.70, 0.72, 1.0)))

    # Spawn at the middle of the approach platform, surface level.
    origin = np.array([self.flat_length * 0.5, 0.0, 0.0])
    return TerrainOutput(origin=origin, geometries=geoms)


@dataclass(kw_only=True)
class PodiumTerrainCfg(SubTerrainCfg):
    """Flat approach -> N steps -> a ledge that simply ENDS -> lower floor.

    This is the terrain for "climb two steps, then the steps run out and you
    step into nothing".  Unlike :class:`StairTerrainCfg` there is no top
    landing: the last tread is a cliff.  Walking off it drops the robot by
    ``n_steps * riser + drop`` onto a lower floor, which is where the fall and
    the get-back-up are supposed to happen.

    Why bother, instead of just ending the episode at the top: a policy that is
    only ever rewarded for reaching the top never learns what to do when the
    ground disappears, and never learns that falling is survivable.  Here the
    episode keeps running after the fall, so the only way to score is to get up.

    Dimensions are the measured ones from :class:`StairTerrainCfg`
    (foot 43.5 x 54.5 mm, one gait cycle 126-141 mm), so one tread holds
    exactly one foot -- left foot on step 1, right foot on step 2.
    """

    flat_length: float = 0.50
    """Approach platform before the first step (m)."""

    tread: float = 0.07
    """Depth of each step (m). One foot per tread on purpose."""

    n_steps: int = 2
    """Steps before the ledge. 2 -> one tread per foot."""

    riser: float = 0.012
    """Step height (m)."""

    drop: float = 0.05
    """How far the floor past the ledge sits BELOW the approach level (m).

    The total fall from the last tread is ``n_steps * riser + drop``; at the
    defaults that is 74 mm, about 60% of the 126 mm stance height -- enough that
    the duck genuinely tumbles rather than casually stepping down.
    """

    recovery_length: float = 0.60
    """Flat lower floor past the ledge, so there is room to land and stand (m)."""

    thickness: float = 0.4
    """Block thickness below the surface (m)."""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del difficulty, rng  # fixed geometry: the curriculum does not apply
        riser = self.riser
        width = self.size[1]
        t = self.thickness
        top_z = self.n_steps * riser
        ledge_x = self.flat_length + self.n_steps * self.tread
        total = ledge_x + self.recovery_length
        assert total <= self.size[0], (
            f"flat + steps + recovery ({total:.3f}) exceeds terrain size[0] "
            f"({self.size[0]})"
        )

        body = spec.body("terrain")
        geoms = []

        # 1) approach platform, surface at z = 0
        flat = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.flat_length / 2.0, width / 2.0, t / 2.0),
            pos=(self.flat_length / 2.0, 0.0, -t / 2.0),
        )
        geoms.append(TerrainGeometry(geom=flat, color=(0.62, 0.62, 0.65, 1.0)))

        # 2) the steps
        for i in range(self.n_steps):
            top = (i + 1) * riser
            cz = (top - t) / 2.0
            cx = self.flat_length + (i + 0.5) * self.tread
            step = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(self.tread / 2.0, width / 2.0, (top + t) / 2.0),
                pos=(cx, 0.0, cz),
            )
            shade = 0.86 if i % 2 == 0 else 0.80
            geoms.append(TerrainGeometry(geom=step, color=(shade, 0.74, 0.60, 1.0)))

        # 3) lower floor past the ledge -- deliberately NOT level with the top,
        #    so stepping off the last tread is a fall.
        floor_z = -self.drop
        floor = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.recovery_length / 2.0, width / 2.0, t / 2.0),
            pos=(
                ledge_x + self.recovery_length / 2.0,
                0.0,
                floor_z - t / 2.0,
            ),
        )
        geoms.append(TerrainGeometry(geom=floor, color=(0.55, 0.58, 0.60, 1.0)))

        # Spawn at the middle of the approach platform, surface level.
        origin = np.array([self.flat_length * 0.5, 0.0, 0.0])
        del top_z
        return TerrainOutput(origin=origin, geometries=geoms)
