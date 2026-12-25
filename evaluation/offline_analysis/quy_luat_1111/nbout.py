import json,sys
nb=json.load(open(sys.argv[1]))
for i,c in enumerate(nb["cells"]):
    if c["cell_type"]!="code": continue
    for o in c.get("outputs",[]):
        t="".join(o.get("text",[])) if "text" in o else ("".join(o.get("traceback",[])) if "traceback" in o else str(list(o.get("data",{}).keys())))
        print(f"--- cell {i} [{o.get('output_type')}/{o.get('name','')}]"); print(t[:6000])
