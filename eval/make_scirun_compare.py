"""
Build a SCIRun network that shows versions of the same surfaces (e.g. before
and after a repair) in separate ViewScene windows, so they can be opened
next to each other.

Every surface gets its own ReadField -> ShowField, and every version its own
ViewScene. Each ShowField's Field Name (and a note on it) names the surface and version.
The modules are copied from a template network your SCIRun wrote (it needs
at least one ReadField, ShowField and ViewScene), so the file format stays
what SCIRun expects.

To run:
python eval/make_scirun_compare.py OUT.srn5 --template TEMPLATE.srn5 \
    --version before name=path.stl[:r,g,b[:transparency]] ... \
    --version after name=path.stl[:r,g,b[:transparency]] ...
"""
import argparse
import copy
import re
import sys
import xml.etree.ElementTree as ET

from make_scirun_network import _add_notes, _items, _parse, _set_count, \
    _state_value

# Spacing of the modules in the network editor.
COLUMN, ROW = 190.0, 140.0


# A copy of an archive entry that can come after the original: Boost writes
# the class id (and tracking level, version) only the first time a type
# appears, so the copy must not carry them.
def _copy(item):
    clone = copy.deepcopy(item)
    for element in clone.iter():
        for key in ("class_id", "tracking_level", "version"):
            element.attrib.pop(key, None)
    return clone


# Replaces the entries of `parent` with `entries` (the first keeps its class
# ids, the rest are plain copies).
def _refill(parent, first, entries):
    for item in _items(parent):
        parent.remove(item)
    for k, fill in enumerate(entries):
        item = first if k == 0 else _copy(first)
        fill(item)
        parent.append(item)
    _set_count(parent)


def _set(element, path, text):
    element.find(path).text = text


def build(template, out_path, versions):
    root = ET.parse(template).getroot()
    info = root.find("networkFile/networkInfo")
    modules = info.find("modules")
    by_id = {item.find("first").text: item for item in _items(modules)}
    for needed in ("ReadField:0", "ShowField:0", "ViewScene:0"):
        if needed not in by_id:
            sys.exit(f"template lacks {needed}")

    surfaces = [(v, s) for v, (_, group) in enumerate(versions)
                for s in group]
    count = len(surfaces)

    # Modules: readers, then viewers, then scenes (the template's order, so
    # each type's first entry still comes first).
    reader, shower, scene = (by_id["ReadField:0"], by_id["ShowField:0"],
                             by_id["ViewScene:0"])
    entries = []
    for k, (_, surface) in enumerate(surfaces):
        def fill(item, k=k, surface=surface):
            _set(item, "first", f"ReadField:{k}")
            _state_value(item, "Filename").text = surface["path"]
        entries.append((reader, fill))
    for k, (v, surface) in enumerate(surfaces):
        def fill(item, k=k, surface=surface, v=v):
            _set(item, "first", f"ShowField:{k}")
            _state_value(item, "FieldName").text = \
                f"{surface['name']} {versions[v][0]}"
            r, g, b = surface["color"]
            _state_value(item, "DefaultMeshColor").text = f"Color({r},{g},{b})"
            see_through = surface["transparency"] > 0
            _state_value(item, "FaceTransparency").text = str(int(see_through))
            _state_value(item, "FaceTransparencyValue").text = (
                f"{1 - surface['transparency']:.17e}" if see_through
                else "1.00000000000000000e+00")
        entries.append((shower, fill))
    for v in range(len(versions)):
        entries.append((scene, lambda item, v=v: _set(item, "first",
                                                      f"ViewScene:{v}")))
    for item in _items(modules):
        modules.remove(item)
    seen = set()
    for original, fill in entries:
        item = original if id(original) not in seen else _copy(original)
        seen.add(id(original))
        fill(item)
        modules.append(item)
    _set_count(modules)
    names = [item.find("first").text for item in _items(modules)]

    # Where each module sits in the editor: a column per surface, its scene
    # under the middle of its version's columns.
    def place(name):
        kind, index = name.split(":")
        index = int(index)
        if kind == "ViewScene":
            columns = [k for k, (v, _) in enumerate(surfaces) if v == index]
            x = sum(columns) / len(columns)
            return (x + 0.5 * index) * COLUMN, 2 * ROW
        version = surfaces[index][0]
        return (index + 0.5 * version) * COLUMN, (0 if kind == "ReadField"
                                                  else ROW)

    positions = root.find(".//modulePositions")
    first = _items(positions)[0]

    def position_fill(name):
        def fill(item):
            x, y = place(name)
            _set(item, "first", name)
            _set(item, "second/first", f"{x:.17e}")
            _set(item, "second/second", f"{y:.17e}")
        return fill
    _refill(positions, first, [position_fill(n) for n in names])

    tags = root.find(".//moduleTags")
    first = _items(tags)[0]
    _refill(tags, first,
            [lambda item, n=n: (_set(item, "first", n),
                                _set(item, "second", "-1")) for n in names])

    # Connections: reader k -> viewer k -> its version's scene, one scene
    # port per surface.
    connections = info.find("connections")
    first = _items(connections)[0]
    wires = []
    for k, (v, _) in enumerate(surfaces):
        wires.append((f"ReadField:{k}", "Field", 0,
                      f"ShowField:{k}", "Field", 0))
    port = [0] * len(versions)
    for k, (v, _) in enumerate(surfaces):
        wires.append((f"ShowField:{k}", "SceneGraph", 0,
                      f"ViewScene:{v}", "GeneralGeom", port[v]))
        port[v] += 1

    def wire_fill(wire):
        def fill(item):
            a, a_port, a_id, b, b_port, b_id = wire
            _set(item, "moduleId1_", a)
            _set(item, "port1_/name", a_port)
            _set(item, "port1_/id", str(a_id))
            _set(item, "moduleId2_", b)
            _set(item, "port2_/name", b_port)
            _set(item, "port2_/id", str(b_id))
        return fill
    _refill(connections, first, [wire_fill(w) for w in wires])

    # Anything else keyed by module (notes, disabled modules) starts empty.
    for tag in ("moduleNotes", "disabledModules", "disabledConnections",
                "connectionNotes"):
        for parent in root.iter(tag):
            for item in _items(parent):
                parent.remove(item)
            _set_count(parent)

    text = ET.tostring(root, encoding="unicode")
    labels = {f"ShowField:{k}": f"{surface['name']} {versions[v][0]}"
              for k, (v, surface) in enumerate(surfaces)}
    text = _add_notes(text, labels)
    text = re.sub(r"<(\w+)((?:\s[^<>]*?)?)\s*/>", r"<\1\2></\1>", text)
    counter = iter(range(10 ** 7))
    text = re.sub(r'\bobject_id="_\d+"',
                  lambda _: f'object_id="_{next(counter)}"', text)
    with open(out_path, "w") as out:
        out.write('<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n'
                  '<!DOCTYPE boost_serialization>\n')
        out.write(text)
        out.write("\n")


def _versions(argv):
    """Splits `--version NAME spec spec ... --version NAME ...`."""
    versions = []
    for arg in argv:
        if versions and versions[-1][0] is None:
            versions[-1] = (arg, [])
        elif arg == "--version":
            versions.append((None, []))
        elif versions:
            versions[-1][1].append(_parse(arg))
        else:
            sys.exit(f"surface {arg} given before any --version")
    if not versions or any(not group for _, group in versions):
        sys.exit("give at least one --version NAME with surfaces")
    return versions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output")
    parser.add_argument("--template", required=True)
    args, rest = parser.parse_known_args()
    build(args.template, args.output, _versions(rest))
    print(f"Wrote {args.output}")
