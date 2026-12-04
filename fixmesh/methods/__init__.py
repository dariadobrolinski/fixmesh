"""One file per repair method, so they can be compared side by side.

kenichi      -- Kenichi's original cut_repair (cut, keep largest, PyMeshFix fill)
cut          -- cut_repair: cut the crossing faces, reattach cut-off gyri,
                patch the holes with PyMeshFix, repeat until clean
push_apart   -- push crossing walls apart instead of cutting; cut leftovers
push_apart_multi -- push_apart across several surfaces, kept as separate files;
                what is left at the end is trimmed off (see trim)
trim         -- slice off the part of an inner surface that sticks out through
                the surface around it, near the crossings only
detach       -- Kenichi's original detach_repair (shrink inner mesh)
"""
from .cut import cut_repair
from .detach import detach_repair
from .push_apart import push_apart_repair
from .push_apart_multi import push_apart_multi_repair
from .trim import trim_inner_surface
from .kenichi import cut_repair as kenichi_cut_repair

__all__ = ["cut_repair", "detach_repair", "kenichi_cut_repair",
           "push_apart_repair", "push_apart_multi_repair",
           "trim_inner_surface"]
