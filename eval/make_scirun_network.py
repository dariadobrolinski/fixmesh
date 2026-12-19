"""
Build a SCIRun network that shows several surfaces together in one scene.

It reuses a network you already have as a template (one ReadField -> ShowField
per surface, all feeding ViewScene:0), so the file format stays exactly what
your SCIRun wrote. Unused modules are removed, the rest are pointed at your
files and given a colour (and transparency, so nested surfaces can be seen).

To run:
python eval/make_scirun_network.py OUT.srn5 --template TEMPLATE.srn5 \
    name=path.stl[:r,g,b[:transparency]] ...

e.g. skin=out/push_apart_skin.stl:0.96,0.8,0.69:0.25
The template needs at least as many ReadField/ShowField pairs as surfaces.
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET


def _items(parent):
    return [child for child in parent if child.tag == "item"]


def _set_count(parent):
    count = parent.find("count")
    if count is not None:
        count.text = str(len(_items(parent)))


def _state_value(module_item, key):
    """The innermost <value> element of a module state entry."""
    for entry in module_item.iter("item"):
        name = entry.find("first/name")
        if name is not None and name.text == key:
            outer = entry.find("second/value")
            if outer is not None:
                inner = [c for c in outer if c.tag == "value"]
                return inner[0] if inner else None
    raise KeyError(key)


def build(template, out_path, surfaces):
    tree = ET.parse(template)
    root = tree.getroot()
    info = root.find("networkFile/networkInfo")
    count = len(surfaces)

    wanted = ({f"ReadField:{k}" for k in range(count)}
              | {f"ShowField:{k}" for k in range(count)} | {"ViewScene:0"})
    modules = info.find("modules")
    have = {item.find("first").text for item in _items(modules)}
    missing = wanted - have
    if missing:
        sys.exit(f"template lacks {sorted(missing)}; use a bigger template")
    removed = have - wanted

    # Drop every module (and its position, tag...) we don't use.
    for parent in root.iter():
        kids = _items(parent)
        if not kids:
            continue
        keys = [k.find("first") for k in kids]
        if all(k is not None and k.text and re.match(r"\w+:\d+$", k.text)
               for k in keys):
            for kid, key in zip(kids, keys):
                if key.text in removed:
                    parent.remove(kid)
            _set_count(parent)

    # Connections: readers to viewers as they were, every viewer into scene 0.
    connections = info.find("connections")
    for item in _items(connections):
        first, second = item.find("moduleId1_").text, item.find("moduleId2_").text
        if first in removed:
            connections.remove(item)
        elif first.startswith("ShowField"):
            # Whatever scene it fed in the template, it now feeds scene 0.
            item.find("moduleId2_").text = "ViewScene:0"
            item.find("port2_/id").text = first.split(":")[1]
        elif second in removed:
            connections.remove(item)
    _set_count(connections)

    for item in _items(modules):
        name = item.find("first").text
        kind, index = name.split(":")
        if kind == "ReadField":
            _state_value(item, "Filename").text = surfaces[int(index)]["path"]
        elif kind == "ShowField":
            surface = surfaces[int(index)]
            r, g, b = surface["color"]
            _state_value(item, "DefaultMeshColor").text = f"Color({r},{g},{b})"
            see_through = surface["transparency"] > 0
            _state_value(item, "FaceTransparency").text = str(int(see_through))
            _state_value(item, "FaceTransparencyValue").text = \
                f"{1 - surface['transparency']:.17e}" if see_through else \
                "1.00000000000000000e+00"

    # Every reference must point at something that is still in the file.
    text = ET.tostring(root, encoding="unicode")
    defined = set(re.findall(r'object_id="(_\d+)"', text))
    refs = set(re.findall(r'object_id_reference="(_\d+)"', text))
    if refs - defined:
        sys.exit(f"dangling object references after trimming: {refs - defined}")

    # Boost archives are stricter than XML: empty tags must be written open and
    # shut (<value></value>), and object ids must run 0, 1, 2... with no gaps
    # in the order they appear, which removing modules breaks.
    text = re.sub(r"<(\w+)((?:\s[^<>]*?)?)\s*/>", r"<\1\2></\1>", text)
    counter = iter(range(10 ** 7))
    text = re.sub(r'\bobject_id="_\d+"',
                  lambda _: f'object_id="_{next(counter)}"', text)

    with open(out_path, "w") as out:
        out.write('<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>\n'
                  '<!DOCTYPE boost_serialization>\n')
        out.write(text)
        out.write("\n")


# Labels modules ({module id: text}) with module notes (what
# SCIRun's "Edit note" writes). The note types are new to the archive, so they
# take the class ids right after the notes map, and every later class id moves
# up by two.
def _add_notes(text, labels):
    match = re.search(r'<moduleNotes class_id="(\d+)"[^>]*>\s*<count>0</count>'
                      r'\s*<item_version>0</item_version>\s*</moduleNotes>', text)
    if match is None:
        sys.exit("template's module notes are not empty; can't add labels")
    base = int(match.group(1))

    def shift(m):
        n = int(m.group(2))
        return f'{m.group(1)}="{n + 2 if n > base else n}"'
    head, tail = text[:match.start()], text[match.end():]
    tail = re.sub(r'(class_id(?:_reference)?)="(\d+)"', shift, tail)

    def escape(t):
        return (t.replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace('"', "&quot;"))
    items = []
    for k, (module, name) in enumerate(labels.items()):
        html = escape(f'<p><span style="color:#ffffff;">{escape(name)}</span></p>')
        ids = (f' class_id="{base + 1}" tracking_level="0" version="0"', 
               f' class_id="{base + 2}" tracking_level="0" version="0"') \
            if k == 0 else ("", "")
        items.append(f"<item{ids[0]}><first>{module}</first>"
                     f"<second{ids[1]}><noteHTML>{html}</noteHTML>"
                     f"<noteText>{escape(name)}</noteText><position>0</position>"
                     f"<fontSize>13</fontSize></second></item>")
    notes = (f'<moduleNotes class_id="{base}" tracking_level="0" version="0">'
             f"<count>{len(labels)}</count><item_version>0</item_version>"
             + "".join(items) + "</moduleNotes>")
    return head + notes + tail


def _parse(spec):
    name, _, rest = spec.partition("=")
    path, *extras = rest.split(":")
    color = tuple(float(x) for x in extras[0].split(",")) if extras else (1, 1, 1)
    transparency = float(extras[1]) if len(extras) > 1 else 0.0
    return dict(name=name, path=path, color=color, transparency=transparency)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output")
    parser.add_argument("--template", required=True)
    parser.add_argument("surfaces", nargs="+", metavar="name=path[:r,g,b[:t]]")
    args = parser.parse_args()
    build(args.template, args.output, [_parse(s) for s in args.surfaces])
    print(f"Wrote {args.output}")
