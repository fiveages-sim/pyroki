from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Optional, cast

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import numpy as onp
import trimesh
import yourdfpy
from jaxtyping import Array, Float, Int
from loguru import logger

if TYPE_CHECKING:
    from pyroki._robot import Robot

from .._robot_urdf_parser import RobotURDFParser
from ._collision import collide, colldist_from_sdf
from ._geometry import Capsule, CollGeom, Sphere


@jdc.pytree_dataclass
class RobotCollision:
    """Collision model for a robot, integrated with pyroki kinematics."""

    num_links: jdc.Static[int]
    """Number of links in the model (matches kinematics links)."""
    link_names: jdc.Static[tuple[str, ...]]
    """Names of the links corresponding to link indices."""
    coll: CollGeom
    """Collision geometries for the robot (relative to their parent link frame)."""

    active_idx_i: jdc.Static[tuple[int, ...]]
    """First index of active self-collision pairs (link indices for capsule, geometry indices for sphere)."""
    active_idx_j: jdc.Static[tuple[int, ...]]
    """Second index of active self-collision pairs (link indices for capsule, geometry indices for sphere)."""

    _geom_to_link_idx: Int[Array, " num_geoms"]
    """Maps each geometry to its parent link index (for FK transform lookup)."""

    @staticmethod

    def from_urdf(
        urdf: yourdfpy.URDF,
        user_ignore_pairs: tuple[tuple[str, str], ...] = (),
        ignore_immediate_adjacents: bool = True,
        ignore_k_hop_adjacents: int = 1,
        only_link_pairs: tuple[tuple[str, str], ...] | None = None,
    ):
        """
        Build a differentiable robot collision model from a URDF.

        Args:
            urdf: The URDF object (used to load collision meshes).
            user_ignore_pairs: Additional pairs of link names to ignore for self-collision.
            ignore_immediate_adjacents: If True, automatically ignore collisions
                between adjacent (parent/child) links based on the URDF structure.
            ignore_k_hop_adjacents: Ignore collisions between links whose shortest-path
                distance in the URDF kinematic tree is <= k. Use 1 to ignore only
                immediate adjacents (parent/child). Use 2+ to ignore near-neighbors
                along a chain (often necessary when collision geometry is conservative).
            only_link_pairs: If non-empty, self-collision checking uses **only** these
                link pairs (plus all geometry pairs between those two links in sphere mode).
                When set, `user_ignore_pairs` / k-hop ignore logic is skipped for pair
                generation (you explicitly choose the pairs).
        """
        # Re-load urdf with collision data if not already loaded.
        filename_handler = urdf._filename_handler  # pylint: disable=protected-access
        try:
            has_collision = any(link.collisions for link in urdf.link_map.values())
            if not has_collision:
                urdf = yourdfpy.URDF(
                    robot=urdf.robot,
                    filename_handler=filename_handler,
                    load_collision_meshes=True,
                )
        except Exception as e:
            logger.warning(f"Could not reload URDF with collision meshes: {e}")

        _, link_info = RobotURDFParser.parse(urdf)
        link_name_list = link_info.names  # Use names from parser

        # Gather all collision meshes.
        # The order of cap_list must match link_name_list.
        cap_list = list[Capsule]()
        link_has_collision = list[bool]()
        for link_name in link_name_list:
            mesh = RobotCollision._get_trimesh_collision_geometries(urdf, link_name)
            link_has_collision.append(bool(getattr(mesh, "is_empty", True) is False))
            cap_list.append(
                Capsule.from_trimesh(
                    mesh
                )
            )

        # Convert list of trimesh objects into a batched Capsule object.
        capsules = cast(Capsule, jax.tree.map(lambda *args: jnp.stack(args), *cap_list))
        assert capsules.get_batch_axes() == (link_info.num_links,)

        # Directly compute active pair indices
        active_idx_i, active_idx_j = RobotCollision._compute_collision_pair_indices(
            link_names=link_name_list,
            urdf=urdf,
            user_ignore_pairs=user_ignore_pairs,
            ignore_immediate_adjacents=ignore_immediate_adjacents,
            ignore_k_hop_adjacents=ignore_k_hop_adjacents,
            link_has_collision=onp.asarray(link_has_collision, dtype=onp.bool_),
            only_link_pairs=only_link_pairs,
        )

        logger.info(
            f"Created RobotCollision with {link_info.num_links} links and "
            f"{len(active_idx_i)} active self-collision pairs."
            + (
                f" (only_link_pairs={len(only_link_pairs)})"
                if only_link_pairs
                else ""
            )
        )

        return RobotCollision(
            num_links=link_info.num_links,
            link_names=link_name_list,
            active_idx_i=active_idx_i,
            active_idx_j=active_idx_j,
            coll=capsules,
            _geom_to_link_idx=jnp.arange(link_info.num_links, dtype=jnp.int32),
        )

    @staticmethod
    def from_sphere_decomposition(
        sphere_decomposition: dict[str, dict[str, list]],
        urdf: yourdfpy.URDF,
        user_ignore_pairs: tuple[tuple[str, str], ...] = (),
        ignore_immediate_adjacents: bool = True,
        only_link_pairs: tuple[tuple[str, str], ...] | None = None,
    ) -> "RobotCollision":
        """
        Build a RobotCollision model from sphere decomposition data.

        Args:
            sphere_decomposition: Dict mapping link names to sphere specs.
                Format: {'link_name': {'centers': [[x,y,z], ...], 'radii': [r, ...]}, ...}
                Links not in this dict will have no collision geometry (empty).
            urdf: URDF object used to determine link names and compute ignore pairs.
            user_ignore_pairs: Additional pairs of link names to ignore for self-collision.
            ignore_immediate_adjacents: If True, automatically ignore collisions
                between adjacent (parent/child) links based on the URDF structure.
            only_link_pairs: If non-empty, only these link pairs contribute self-collision.

        Returns:
            RobotCollision configured for sphere-based collision checking.
        """
        _, link_info = RobotURDFParser.parse(urdf)
        link_names = link_info.names
        num_links = len(link_names)

        # Validate sphere_decomposition structure
        assert all(
            d.keys() == {"centers", "radii"} for d in sphere_decomposition.values()
        )
        for link_name, link_data in sphere_decomposition.items():
            assert isinstance(link_data, dict)
            centers = link_data.get("centers", [])
            radii = link_data.get("radii", [])
            assert centers is not None and radii is not None
            assert len(centers) == len(radii)
            assert all(len(c) == 3 for c in centers)
            assert all(r >= 0 for r in radii)

        # Build flat sphere arrays and track link indices
        all_centers: list[list[float]] = []
        all_radii: list[float] = []
        sphere_link_indices: list[int] = []
        geom_counts: list[int] = []

        for link_idx, link_name in enumerate(link_names):
            link_data = sphere_decomposition.get(
                link_name, {"centers": [], "radii": []}
            )
            link_centers = link_data.get("centers", [])
            link_radii = link_data.get("radii", [])
            assert link_centers is not None and link_radii is not None

            geom_counts.append(len(link_centers))

            for center, radius in zip(link_centers, link_radii):
                all_centers.append(list(center))
                all_radii.append(float(radius))
                sphere_link_indices.append(link_idx)


        num_geoms = len(all_centers)
        assert num_geoms > 0, "No spheres found in the provided decomposition."

        # Create flat Sphere with shape (num_geoms,)
        centers_array = jnp.array(all_centers)  # (num_geoms, 3)
        radii_array = jnp.array(all_radii)  # (num_geoms,)
        spheres = Sphere.from_center_and_radius(centers_array, radii_array)
        assert spheres.get_batch_axes() == (num_geoms,)

        # Compute flat geometry-pair indices
        active_idx_i, active_idx_j = RobotCollision._compute_collision_pair_indices(
            link_names=link_names,
            urdf=urdf,
            user_ignore_pairs=user_ignore_pairs,
            ignore_immediate_adjacents=ignore_immediate_adjacents,
            geom_counts=onp.array(geom_counts, dtype=onp.int32),
            only_link_pairs=only_link_pairs,
        )

        logger.info(
            f"Created RobotCollision (sphere mode) with {num_links} links, "
            f"{num_geoms} total spheres, and {len(active_idx_i)} active pairs."
        )

        return RobotCollision(
            num_links=num_links,
            link_names=link_names,
            coll=spheres,
            active_idx_i=active_idx_i,
            active_idx_j=active_idx_j,
            _geom_to_link_idx=jnp.array(sphere_link_indices, dtype=jnp.int32),
        )

    @staticmethod
    def _compute_collision_pair_indices(
        link_names: tuple[str, ...],
        urdf: yourdfpy.URDF | None,
        user_ignore_pairs: tuple[tuple[str, str], ...],
        ignore_immediate_adjacents: bool,
        ignore_k_hop_adjacents: int = 1,
        link_has_collision: onp.ndarray | None = None,
        geom_counts: onp.ndarray | None = None,
        only_link_pairs: tuple[tuple[str, str], ...] | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """
        Compute collision pair indices for self-collision checking.

        When geom_counts is None (capsule mode), returns link-level indices.
        When geom_counts is provided (sphere mode), returns flat geometry-level indices.

        Args:
            link_names: Tuple of link names in order.
            urdf: URDF object for adjacency info.
            user_ignore_pairs: Pairs of link names to explicitly ignore.
            ignore_immediate_adjacents: Whether to ignore parent-child pairs from URDF.
            geom_counts: Array of geometry counts per link. If None, returns link indices.
            only_link_pairs: If non-empty, only these link pairs are active (no broad scan).

        Returns:
            Tuple of (active_i, active_j) index arrays.
        """
        num_links = len(link_names)
        link_name_to_idx = {name: i for i, name in enumerate(link_names)}

        # Treat capsule mode as 1 geometry per link.
        if geom_counts is None:
            geom_counts = onp.ones(num_links, dtype=onp.int32)

        geom_offsets = onp.zeros(num_links + 1, dtype=onp.int32)
        geom_offsets[1:] = onp.cumsum(geom_counts)

        # --- Explicit pair list only (fast path) ---------------------------------
        if only_link_pairs is not None and len(only_link_pairs) > 0:
            idx_i: list[int] = []
            idx_j: list[int] = []
            seen: set[tuple[int, int]] = set()
            for name1, name2 in only_link_pairs:
                if name1 not in link_name_to_idx or name2 not in link_name_to_idx:
                    logger.warning(
                        f"only_link_pairs: skipping unknown link pair ({name1!r}, {name2!r})"
                    )
                    continue
                a = int(link_name_to_idx[name1])
                b = int(link_name_to_idx[name2])
                li, lj = (a, b) if a < b else (b, a)
                if li == lj:
                    continue
                if (li, lj) in seen:
                    continue
                seen.add((li, lj))
                if link_has_collision is not None:
                    m = onp.asarray(link_has_collision, dtype=onp.bool_)
                    if m.shape == (num_links,) and (
                        not bool(m[li]) or not bool(m[lj])
                    ):
                        logger.warning(
                            f"only_link_pairs: skipping pair with missing collision geometry "
                            f"({link_names[li]!r}, {link_names[lj]!r})"
                        )
                        continue
                for gi in range(int(geom_counts[li])):
                    for gj in range(int(geom_counts[lj])):
                        idx_i.append(int(geom_offsets[li] + gi))
                        idx_j.append(int(geom_offsets[lj] + gj))
            if not idx_i:
                raise ValueError(
                    "only_link_pairs produced zero active pairs. Check link names and "
                    "collision geometry availability."
                )
            logger.info(
                f"RobotCollision: only_link_pairs mode with {len(idx_i)} geometry pairs "
                f"from {len(seen)} link pairs."
            )
            return (tuple(idx_i), tuple(idx_j))

        # Build ignore set with normalized pairs (smaller index first).
        # Self-collision pairs not needed since loop uses li < lj.
        ignore_set: set[tuple[int, int]] = set()

        # If a link has no collision geometry, exclude it from all self-collision pairs.
        # Otherwise its default/empty capsule (pose=identity,size=0) can create many false
        # near-collisions (distance ~ 0) and dominate the objective.
        if link_has_collision is not None:
            m = onp.asarray(link_has_collision, dtype=onp.bool_)
            if m.shape == (num_links,):
                empty_links = onp.nonzero(~m)[0].tolist()
                for li in empty_links:
                    for lj in range(num_links):
                        if li == lj:
                            continue
                        ignore_set.add((min(int(li), int(lj)), max(int(li), int(lj))))

        if urdf is not None and (ignore_immediate_adjacents or (ignore_k_hop_adjacents is not None and ignore_k_hop_adjacents > 1)):
            # Build undirected link adjacency graph from URDF joints.
            adj: dict[int, list[int]] = {i: [] for i in range(num_links)}
            for joint in urdf.joint_map.values():
                parent_name = joint.parent
                child_name = joint.child
                if parent_name not in link_name_to_idx or child_name not in link_name_to_idx:
                    continue
                a = link_name_to_idx[parent_name]
                b = link_name_to_idx[child_name]
                if a == b:
                    continue
                adj[a].append(b)
                adj[b].append(a)

            k = int(ignore_k_hop_adjacents) if ignore_k_hop_adjacents is not None else 1
            k = max(1, k)
            if ignore_immediate_adjacents:
                k = max(k, 1)

            # Add all pairs with graph distance <= k.
            # For num_links ~ O(50) this BFS-per-node is cheap and robust to naming/order.
            for src in range(num_links):
                # BFS up to depth k.
                seen = {src: 0}
                q = [src]
                while q:
                    cur = q.pop(0)
                    d = seen[cur]
                    if d >= k:
                        continue
                    for nxt in adj.get(cur, []):
                        if nxt in seen:
                            continue
                        seen[nxt] = d + 1
                        q.append(nxt)
                for dst, dist in seen.items():
                    if dst == src:
                        continue
                    if dist <= k:
                        ignore_set.add((min(src, dst), max(src, dst)))

        for name1, name2 in user_ignore_pairs:
            if name1 in link_name_to_idx and name2 in link_name_to_idx:
                idx1 = link_name_to_idx[name1]
                idx2 = link_name_to_idx[name2]
                ignore_set.add((min(idx1, idx2), max(idx1, idx2)))

        idx_i = []
        idx_j = []

        for li in range(num_links):
            for lj in range(li + 1, num_links):
                if (li, lj) in ignore_set:
                    continue

                for gi in range(geom_counts[li]):
                    for gj in range(geom_counts[lj]):
                        idx_i.append(int(geom_offsets[li] + gi))
                        idx_j.append(int(geom_offsets[lj] + gj))

        return (tuple(idx_i), tuple(idx_j))

    @staticmethod
    def _get_trimesh_collision_geometries(
        urdf: yourdfpy.URDF, link_name: str
    ) -> trimesh.Trimesh:
        """Extracts trimesh collision geometries for a given link name, applying relative transforms."""
        if link_name not in urdf.link_map:
            return trimesh.Trimesh()

        link = urdf.link_map[link_name]
        filename_handler = urdf._filename_handler
        coll_meshes = []

        for collision in link.collisions:
            geom = collision.geometry
            mesh: Optional[trimesh.Trimesh] = None

            # Get the transform of the collision geometry relative to the link frame
            if collision.origin is not None:
                transform = collision.origin
            else:
                transform = jaxlie.SE3.identity().as_matrix()

            if geom.box is not None:
                mesh = trimesh.creation.box(extents=geom.box.size)
            elif geom.cylinder is not None:
                mesh = trimesh.creation.cylinder(
                    radius=geom.cylinder.radius, height=geom.cylinder.length
                )
            elif geom.sphere is not None:
                mesh = trimesh.creation.icosphere(radius=geom.sphere.radius)
            elif geom.mesh is not None:
                try:
                    mesh_path = geom.mesh.filename
                    loaded_obj = trimesh.load(
                        file_obj=filename_handler(mesh_path), force="mesh"
                    )

                    scale = (
                        geom.mesh.scale
                        if geom.mesh.scale is not None
                        else [1.0, 1.0, 1.0]
                    )

                    if isinstance(loaded_obj, trimesh.Trimesh):
                        mesh = loaded_obj.copy()
                        mesh.apply_scale(scale)
                    elif isinstance(loaded_obj, trimesh.Scene):
                        if len(loaded_obj.geometry) > 0:
                            geom_candidate = list(loaded_obj.geometry.values())[0]
                            if isinstance(geom_candidate, trimesh.Trimesh):
                                mesh = geom_candidate.copy()
                                mesh.apply_scale(scale)
                            else:
                                continue
                        else:
                            continue
                    else:
                        continue  # Skip if load result is unexpected

                    if mesh:
                        mesh.fix_normals()

                except Exception as e:
                    logger.error(
                        f"Failed processing mesh '{geom.mesh.filename}' for link '{link_name}': {e}"
                    )
                    continue
            else:
                logger.warning(
                    f"Unsupported collision geometry type for link '{link_name}'."
                )
                continue

            if mesh is not None:
                # Apply the transform specified in the URDF collision tag
                mesh.apply_transform(transform)
                coll_meshes.append(mesh)

        coll_mesh = sum(coll_meshes, trimesh.Trimesh())
        return coll_mesh

    @jdc.jit
    def at_config(
        self, robot: Robot, cfg: Float[Array, "*batch actuated_count"]
    ) -> CollGeom:
        """
        Returns the collision geometry transformed to the given robot configuration.

        Ensures that the link transforms returned by forward kinematics are applied
        to the corresponding collision geometries stored in this object, based on link names.

        Args:
            robot: The Robot instance containing kinematics information.
            cfg: The robot configuration (actuated joints).

        Returns:
            The collision geometry (CollGeom) transformed to the world frame
            according to the provided configuration.
        """
        # Subset collision models (``with_links_for_env_collision``) reuse kinematic link
        # indices via ``_geom_to_link_idx``; they must point into ``robot`` FK output.
        # Do not ``assert jnp.all(...)`` here — that forces a Python bool during trace/JIT.
        Ts_link_world_wxyz_xyz = robot.forward_kinematics(cfg)
        Ts_link_world = jaxlie.SE3(Ts_link_world_wxyz_xyz)
        g_idx = self._geom_to_link_idx

        # Index FK transforms by link for each geometry
        Ts_per_geom = jaxlie.SE3(Ts_link_world.wxyz_xyz[..., g_idx, :])
        return self.coll.transform(Ts_per_geom)

    def with_links_for_env_collision(self, keep_link_indices: tuple[int, ...]) -> RobotCollision:
        """Return a **reduced** collision model: only primitives on the given kinematic links.

        Used to restrict **environment** queries (world obstacles, point clouds, ESDF) to a
        subset of links (e.g. torso + arms, excluding head) while keeping the full model for
        self-collision elsewhere.

        Supported for batched ``Capsule`` / ``Sphere`` assets produced by :meth:`from_urdf` /
        :meth:`from_sphere_decomposition`. Self-collision pairs are recomputed for the kept
        geometry indices only (this model is **not** intended for :meth:`compute_self_collision_distance`
        when pairs are empty; pass the full model for self-collision costs).

        Args:
            keep_link_indices: Kinematic link indices (same indexing as ``self.link_names`` /
                ``robot.links.names``) to retain.

        Returns:
            A new :class:`RobotCollision` with fewer batched collision primitives.
        """
        keep_set = frozenset(int(x) for x in keep_link_indices)
        geom_count = int(self._geom_to_link_idx.shape[0])
        geom_keep = [
            g
            for g in range(geom_count)
            if int(onp.asarray(self._geom_to_link_idx)[g]) in keep_set
        ]
        if len(geom_keep) == geom_count:
            return self
        if not geom_keep:
            raise ValueError(
                "with_links_for_env_collision: no collision geometry lies on the "
                f"requested link indices {sorted(keep_set)!r}."
            )

        idx_jnp = jnp.asarray(geom_keep, dtype=jnp.int32)
        ba_nd = len(self.coll.get_batch_axes())

        def _take_leaf(x: jnp.ndarray) -> jnp.ndarray:
            if x.ndim <= ba_nd:
                return x
            axis = int(x.ndim - ba_nd - 1)
            return jnp.take(x, idx_jnp, axis=axis)

        if isinstance(self.coll, Capsule):
            c = self.coll
            new_coll = Capsule(
                pose=jaxlie.SE3(_take_leaf(c.pose.wxyz_xyz)),
                size=_take_leaf(c.size),
            )
        elif isinstance(self.coll, Sphere):
            s = self.coll
            new_coll = Sphere(
                pose=jaxlie.SE3(_take_leaf(s.pose.wxyz_xyz)),
                size=_take_leaf(s.size),
            )
        else:
            raise TypeError(
                "with_links_for_env_collision only supports Capsule and Sphere batches; "
                f"got {type(self.coll).__name__}."
            )

        new_geom_to_link = jnp.asarray(
            [int(onp.asarray(self._geom_to_link_idx)[g]) for g in geom_keep],
            dtype=jnp.int32,
        )
        new_link_names = tuple(
            str(self.link_names[int(onp.asarray(self._geom_to_link_idx)[g])])
            for g in geom_keep
        )
        old_to_new = {int(g): int(i) for i, g in enumerate(geom_keep)}
        pair_set: set[tuple[int, int]] = set()
        for gi, gj in zip(self.active_idx_i, self.active_idx_j):
            if gi in old_to_new and gj in old_to_new:
                ni, nj = old_to_new[int(gi)], old_to_new[int(gj)]
                if ni == nj:
                    continue
                a, b = (ni, nj) if ni < nj else (nj, ni)
                pair_set.add((a, b))
        new_active_i = tuple(a for a, _ in sorted(pair_set))
        new_active_j = tuple(b for _, b in sorted(pair_set))

        return RobotCollision(
            num_links=len(geom_keep),
            link_names=new_link_names,
            coll=new_coll,
            active_idx_i=new_active_i,
            active_idx_j=new_active_j,
            _geom_to_link_idx=new_geom_to_link,
        )

    def get_link_collision_meshes(self) -> dict[str, trimesh.Trimesh]:
        """Get collision meshes for each link in their local coordinate frames.

        Returns a dict mapping link_name -> trimesh in local link frame.
        The meshes are NOT transformed to world frame - useful for attaching
        to viser frames that are already positioned by ViserUrdf.update_cfg().
        """
        result: dict[str, trimesh.Trimesh] = {}

        num_geoms = len(self._geom_to_link_idx)

        # Per-geometry link naming (URDF capsule layout and ``with_links_for_env_collision``).
        if len(self.link_names) == num_geoms:
            by_name: dict[str, list[int]] = defaultdict(list)
            for g in range(num_geoms):
                by_name[str(self.link_names[g])].append(g)
            for link_name, geom_indices in by_name.items():
                meshes = [self.coll._create_one_mesh((j,)) for j in geom_indices]
                mesh = (
                    cast(trimesh.Trimesh, trimesh.util.concatenate(meshes))
                    if meshes
                    else trimesh.Trimesh()
                )
                result[link_name] = mesh
            return result

        # Sphere-decomposition layout: ``link_names`` lists all kinematic links.
        link_to_geom_indices: dict[int, list[int]] = {
            i: [] for i in range(self.num_links)
        }
        for geom_idx in range(num_geoms):
            link_idx = int(self._geom_to_link_idx[geom_idx])
            link_to_geom_indices[link_idx].append(geom_idx)

        for i, link_name in enumerate(self.link_names):
            geom_indices = link_to_geom_indices[i]
            if len(geom_indices) == 0:
                mesh = trimesh.Trimesh()
            else:
                meshes = [self.coll._create_one_mesh((j,)) for j in geom_indices]
                mesh = cast(trimesh.Trimesh, trimesh.util.concatenate(meshes))
            result[link_name] = mesh

        return result

    def get_swept_capsules(
        self,

        robot: Robot,
        cfg_prev: Float[Array, "*batch actuated_count"],
        cfg_next: Float[Array, "*batch actuated_count"],
    ) -> Capsule:
        """
        Computes swept-volume capsules between two configurations.

        For Capsule mode: Each capsule is decomposed into 5 spheres along its
        axis. Corresponding sphere pairs are connected by capsules.
        Returns shape: (5, *batch, num_links)

        For Sphere mode: Each sphere's position at cfg_prev is connected to its
        position at cfg_next by a capsule. Returns shape: (*batch, num_geoms)

        Args:
            robot: The Robot instance.
            cfg_prev: The starting robot configuration.
            cfg_next: The ending robot configuration.

        Returns:
            A Capsule object representing the swept volumes.
        """
        coll_prev_world = self.at_config(robot, cfg_prev)
        coll_next_world = self.at_config(robot, cfg_next)
        assert coll_prev_world.get_batch_axes() == coll_next_world.get_batch_axes()

        if isinstance(coll_prev_world, Capsule):
            assert isinstance(coll_next_world, Capsule)
            n_segments = 5
            spheres_prev = coll_prev_world.decompose_to_spheres(n_segments)
            spheres_next = coll_next_world.decompose_to_spheres(n_segments)
            assert spheres_prev.get_batch_axes() == spheres_next.get_batch_axes()
            expected_batch = (n_segments,) + cfg_prev.shape[:-1] + (self.num_links,)
            assert spheres_prev.get_batch_axes() == expected_batch
            swept_capsules = Capsule.from_sphere_pairs(spheres_prev, spheres_next)
            assert swept_capsules.get_batch_axes() == expected_batch
            return swept_capsules

        elif isinstance(coll_prev_world, Sphere):
            assert isinstance(coll_next_world, Sphere)
            return Capsule.from_sphere_pairs(coll_prev_world, coll_next_world)

        else:
            raise TypeError(
                f"Unsupported collision geometry type: {type(coll_prev_world)}"
            )

    def compute_self_collision_distance(
        self,
        robot: Robot,
        cfg: Float[Array, "*batch actuated_count"],
    ) -> Float[Array, "*batch num_active_pairs"]:
        """
        Computes the signed distances for active self-collision pairs.

        Args:
            robot: The robot's kinematic model.
            cfg: The robot configuration (actuated joints).

        Returns:
            Signed distances for each active pair.
            Shape: (*batch, num_active_pairs).
            Positive distance means separation, negative means penetration.
        """
        batch_axes = cfg.shape[:-1]

        # Get collision geometry at the current config
        coll = self.at_config(robot, cfg)

        # Extract geometry pairs using precomputed indices
        idx_i = jnp.array(self.active_idx_i, dtype=jnp.int32)
        idx_j = jnp.array(self.active_idx_j, dtype=jnp.int32)

        coll_i = jax.tree.map(lambda x: x[..., idx_i, :], coll)
        coll_j = jax.tree.map(lambda x: x[..., idx_j, :], coll)

        active_distances = collide(coll_i, coll_j)

        num_active_pairs = len(self.active_idx_i)
        assert active_distances.shape == (*batch_axes, num_active_pairs)

        return active_distances

    def self_collision_pair_metrics_np(
        self,
        robot: Any,
        cfg: Float[Array, " actuated_count"],
        margin: float,
        weight: float,
        *,
        sort_by: str = "signed_dist",
    ) -> list[dict[str, float | int | str]]:
        """Numpy / host-side table of each **active** self-collision pair at ``cfg``.

        One row per entry in :meth:`compute_self_collision_distance` (geometry pair).
        ``signed_dist_m`` is the raw signed distance (negative = penetration). ``soft_residual``
        is ``-(colldist_from_sdf(d, margin) * weight)``, i.e. the per-pair contribution that
        enters the least-squares stack before ``flatten``.

        ``sort_by``: ``"signed_dist"`` (ascending: tightest / most penetrated first) or
        ``"soft_residual"`` (descending by absolute soft residual magnitude).
        """
        q = jnp.asarray(cfg, dtype=jnp.float32).reshape(-1)
        sd = self.compute_self_collision_distance(robot, q)
        sd_1d = jnp.reshape(sd, (-1,))
        cd = colldist_from_sdf(sd_1d, jnp.asarray(float(margin), dtype=sd_1d.dtype))
        cd_1d = jnp.reshape(cd, (-1,))
        soft = -(cd_1d * jnp.asarray(float(weight), dtype=cd_1d.dtype))
        sd_np = onp.asarray(jax.device_get(sd_1d), dtype=onp.float64)
        cd_np = onp.asarray(jax.device_get(cd_1d), dtype=onp.float64)
        soft_np = onp.asarray(jax.device_get(soft), dtype=onp.float64)
        gti = onp.asarray(jax.device_get(self._geom_to_link_idx), dtype=onp.int64)

        rows: list[dict[str, float | int | str]] = []
        for p in range(len(self.active_idx_i)):
            gi = int(self.active_idx_i[p])
            gj = int(self.active_idx_j[p])
            li = int(gti[gi])
            lj = int(gti[gj])
            rows.append(
                {
                    "geom_i": gi,
                    "geom_j": gj,
                    "link_i": str(self.link_names[li]),
                    "link_j": str(self.link_names[lj]),
                    "signed_dist_m": float(sd_np[p]),
                    "colldist_sdf": float(cd_np[p]),
                    "soft_residual": float(soft_np[p]),
                }
            )
        if sort_by == "soft_residual":
            rows.sort(key=lambda r: -abs(float(r["soft_residual"])))
        else:
            rows.sort(key=lambda r: float(r["signed_dist_m"]))
        return rows

    def pointcloud_nearest_metrics_np(
        self,
        robot: Any,
        cfg: Float[Array, " actuated_count"],
        pc_geom: Sphere,
        *,
        top_k_links: int = 8,
    ) -> dict[str, Any]:
        """Host-side: which **env-query** geometry is closest to the point cloud, and per-link mins.

        Uses :meth:`compute_world_collision_distance` with this collision model (typically
        ``robot_coll_env`` — only links matching ``world_query_link_patterns``). Distances are
        **signed** in meters (negative = penetration between that robot primitive and a sphere).

        Returns a dict with ``ok: False`` + ``reason`` when the cloud has no spheres or distances
        are unavailable.
        """
        q = jnp.asarray(cfg, dtype=jnp.float32).reshape(-1)
        d = self.compute_world_collision_distance(robot, q, pc_geom)
        d_np = onp.asarray(jax.device_get(d), dtype=onp.float64)
        if d_np.ndim == 1:
            d_np = d_np.reshape(-1, 1)
        elif d_np.ndim > 2:
            d_np = onp.reshape(d_np, (-1, d_np.shape[-1]))
        if d_np.size == 0 or d_np.shape[1] == 0:
            return {"ok": False, "reason": "empty_pointcloud_or_no_spheres"}
        num_g, num_s = int(d_np.shape[0]), int(d_np.shape[1])
        min_per_geom = onp.min(d_np, axis=1)
        gi = int(onp.argmin(min_per_geom))
        global_min = float(min_per_geom[gi])
        sj = int(onp.argmin(d_np[gi]))
        gti = onp.asarray(jax.device_get(self._geom_to_link_idx), dtype=onp.int64)
        if gti.shape[0] != num_g:
            return {
                "ok": False,
                "reason": f"geom_to_link_len_mismatch got={gti.shape[0]} num_geoms={num_g}",
            }

        kin_names = tuple(robot.links.names)
        n_kin = len(kin_names)

        def _kin_link_name(li: int) -> str:
            if 0 <= int(li) < n_kin:
                return str(kin_names[int(li)])
            return f"<invalid_link_idx_{int(li)}>"

        link_min: dict[int, float] = {}
        for g in range(num_g):
            li = int(gti[g])
            v = float(min_per_geom[g])
            if li not in link_min or v < link_min[li]:
                link_min[li] = v
        sorted_links = sorted(link_min.items(), key=lambda x: x[1])[
            : int(onp.clip(int(top_k_links), 1, 256))
        ]
        per_link_top = [
            {"link": _kin_link_name(int(li)), "min_signed_dist_m": float(dm)}
            for li, dm in sorted_links
        ]
        li_nearest = int(gti[gi])
        return {
            "ok": True,
            "global_min_signed_dist_m": global_min,
            "nearest_link": _kin_link_name(li_nearest),
            "nearest_geom_idx": gi,
            "nearest_sphere_idx": sj,
            "dist_at_nearest_geom_sphere_m": float(d_np[gi, sj]),
            "num_geoms": num_g,
            "num_spheres": num_s,
            "per_link_top": per_link_top,
        }

    def compute_world_collision_distance_from_robot_coll(
        self,
        coll_robot_world: CollGeom,
        world_geom: CollGeom,  # Shape: (*batch_world, num_world, ...)
    ) -> Float[Array, "*batch_combined num_geoms num_world"]:
        """Same as :meth:`compute_world_collision_distance` but uses precomputed robot coll in world frame.

        Call :meth:`at_config` once, then this for each world geometry to avoid redundant FK / transforms.
        """
        num_geoms = coll_robot_world.get_batch_axes()[-1]
        batch_cfg_shape = coll_robot_world.get_batch_axes()[:-1]

        world_axes = world_geom.get_batch_axes()
        if len(world_axes) == 0:
            _world_geom = world_geom.broadcast_to((1,))
            num_world = 1
            batch_world_shape: tuple[int, ...] = ()
        else:
            _world_geom = world_geom
            num_world = world_axes[-1]
            batch_world_shape = world_axes[:-1]

        _collide_geoms_vs_world = jax.vmap(collide, in_axes=(-2, None), out_axes=(-2))
        dist_matrix = _collide_geoms_vs_world(coll_robot_world, _world_geom)

        expected_batch_combined = jnp.broadcast_shapes(
            batch_cfg_shape, batch_world_shape
        )
        expected_shape = (*expected_batch_combined, num_geoms, num_world)

        assert dist_matrix.shape == expected_shape, (
            f"Output shape mismatch. Expected {expected_shape}, Got {dist_matrix.shape}. "
            f"Robot axes: {coll_robot_world.get_batch_axes()}, Original World axes: {world_geom.get_batch_axes()}"
        )

        return dist_matrix

    def compute_world_collision_distance(
        self,
        robot: Robot,
        cfg: Float[Array, "*batch_cfg actuated_count"],
        world_geom: CollGeom,  # Shape: (*batch_world, num_world, ...)
    ) -> Float[Array, "*batch_combined num_geoms num_world"]:
        """
        Computes the signed distances between all robot geometries and all world obstacles.

        Args:
            robot: The robot's kinematic model.
            cfg: The robot configuration (actuated joints).
            world_geom: Collision geometry representing world obstacles. If representing a
                single obstacle, it should have batch shape (). If multiple, the last axis
                is interpreted as the collection of world objects (num_world).
                The batch dimensions (*batch_world) must be broadcast-compatible with cfg's
                batch axes (*batch_cfg).

        Returns:
            Matrix of signed distances between each robot geometry and each world object.
            Shape: (*batch_combined, num_geoms, num_world), where num_geoms is the number of
            collision geometries (num_links for capsule mode, total spheres for sphere mode).
            Positive distance means separation, negative means penetration.
        """
        coll_robot_world = self.at_config(robot, cfg)
        return self.compute_world_collision_distance_from_robot_coll(
            coll_robot_world, world_geom
        )
