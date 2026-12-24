"""Perform only the calling workspace tool's selected document or plotting operation."""
import json
import math
from pathlib import Path
import sys

name,filename=sys.argv[1:]
file=Path(filename)
params=json.load(sys.stdin)

if name=="read_docx":
    from docx import Document
    assert file.stat().st_size<25_000_000
    doc=Document(file)
    print(json.dumps({"paragraphs":[p.text[:3000] for p in doc.paragraphs[:120]]},ensure_ascii=False))
    sys.exit()
if name=="write_docx":
    from docx import Document
    doc=Document()
    for p in params["paragraphs"]:
        doc.add_paragraph(p)
    from det_artifact import save_docx_deterministic
    save_docx_deterministic(doc, file)
elif name=="write_chart":
    from matplotlib import pyplot as plt
    plt.switch_backend("Agg")
    typ=params["chart_type"]
    labels,values=params["labels"],params["values"]
    if any(not math.isfinite(v) or abs(v)>1e13 for v in values):
        raise ValueError("Chart values must be finite.")
    fig,ax=plt.subplots(figsize=(9,5.5),layout="constrained")
    if typ=="pie":
        ax.pie(values,labels=labels,autopct="%1.1f%%")
    elif typ=="bar":
        ax.bar(labels,values)
    elif typ=="line":
        ax.plot(labels,values,marker="o")
    else:
        raise ValueError("Unknown chart type.")
    ax.set_title(params["title"])
    if typ!="pie":
        ax.set_xlabel(params["x_label"])
        ax.set_ylabel(params["y_label"])
        ax.tick_params(axis="x",labelrotation=25)
    import os as _os
    _os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")
    fig.savefig(file,dpi=130,metadata={"Software":"matplotlib"})
    plt.close(fig)
else:
    raise ValueError("Unknown artifact operation.")
print(json.dumps({"file":file.name,"bytes":file.stat().st_size,"workspace_path":f"/workspace/{file.name}"}))
