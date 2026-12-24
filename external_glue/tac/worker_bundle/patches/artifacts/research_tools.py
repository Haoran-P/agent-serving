"""Bounded operations on model-selected image regions, PDF rectangles, and LaTeX tables."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from file_tools import FileTools, FILENAME, _tool

HERE=Path(__file__).resolve().parent
TEXT={"type":"string"}
INT={"type":"integer"}
NUM={"type":"number"}
BOX={"type":"array","items":NUM,"minItems":4,"maxItems":4}
CAM_PYTHON="/root/phr/thunderagent-env/.conda/envs/thunderagent/bin/python"
PDFLATEX=HERE/"paper-deps/.TinyTeX/bin/x86_64-linux/pdflatex"


class ResearchTools:
    def __init__(self,workspace,feature):
        self.files=FileTools(workspace,None)
        if feature=="cam":
            self.specifications=[
                _tool("classify_image_region","Classify a full image or a normalized [left,top,right,bottom] crop with pretrained ImageNet ResNet18.",
                      {"filename":FILENAME,"crop":BOX},["filename"]),
                _tool("generate_gradcam","Run pretrained ResNet18 on the supplied image using ImageNet normalization after resize 256 and center crop 224. Select a convolution or residual block, e.g. layer4.1.conv2. Save raw activations, gradients, and JET overlay. Returns top classes and a 7x7 heatmap intensity grid.",
                      {"filename":FILENAME,"layer":TEXT,"target_class":INT,"alpha":NUM,
                       "frame":{"type":"string","enum":["original","center_crop"]},
                       "overlay":FILENAME,"activations":FILENAME,"gradients":FILENAME},
                      ["filename","layer","overlay","activations","gradients"])]
        elif feature=="paper":
            self.specifications=[
                _tool("pdf_layout","Inspect a PDF page in points from its top-left. Returns ordered text lines, image and vector bounding boxes with size and count. Use page numbers starting at one, offset to paginate, and optional query to filter text lines.",
                      {"filename":FILENAME,"page":INT,"offset":INT,"query":TEXT},["filename","page"]),
                _tool("crop_vector_pdf","Save a selected rectangular region of a source page as a single-page vector PDF. Coordinates in points [left,top,right,bottom] measured from the page top-left.",
                      {"filename":FILENAME,"page":INT,"rect":BOX,"output_filename":FILENAME},["filename","page","rect","output_filename"]),
                _tool("compile_latex_table","Compile a workspace .tex file containing a table environment to PDF using pdfLaTeX. Supply the table fragment alone; the tool provides article, booktabs, array, tabularx, multirow if available, graphicx and amsmath. Common formatting, caption and math commands are supported.",
                      {"filename":FILENAME,"output_filename":FILENAME},["filename","output_filename"])]
        else: raise ValueError("Unknown research tool family.")

    def invoke(self,name,args):
        return getattr(self,name)(**args)

    def cam(self,filename,options):
        image=self.files._readable(filename)
        if image.suffix.lower() not in {".jpg",".jpeg",".png"}: raise ValueError("Expected a JPG or PNG image.")
        env={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"}
        p=subprocess.run([CAM_PYTHON,"-B",str(HERE/"render_cam.py")],input=json.dumps({"image":str(image),**options}),
                         text=True,capture_output=True,timeout=75,env=env,cwd=self.files.workspace)
        if p.returncode: raise ValueError("Image analysis failed: "+p.stderr.strip().splitlines()[-1][:400])
        return json.loads(p.stdout)

    def classify_image_region(self,filename,crop=None):
        return self.cam(filename,{"crop":crop} if crop is not None else {})

    def generate_gradcam(self,filename,layer,overlay,activations,gradients,target_class=None,alpha=0.4,frame="original"):
        if not 0<=alpha<=1 or frame not in {"original","center_crop"}: raise ValueError("Invalid blend or frame setting.")
        paths=[self.files._path(v,s) for v,s in zip((overlay,activations,gradients),(".jpg",".pt",".pt"))]
        if len(set(paths))!=3 or self.files._readable(filename) in paths: raise ValueError("Use distinct input and output filenames.")
        with TemporaryDirectory(dir=self.files.workspace) as temp:
            staged=[Path(temp)/p.name for p in paths]
            options=dict(zip(("overlay","activations","gradients"),map(str,staged)))
            options.update(layer=layer,alpha=alpha,frame=frame)
            if target_class is not None: options["target_class"]=target_class
            result=self.cam(filename,options)
            for p,out in zip(staged,paths): p.replace(out)
        result["files"]=[self.files._metadata(path) for path in paths]
        return result

    def pdf_layout(self,filename,page,offset=0,query=""):
        import fitz
        if type(offset)!=int or offset<0: raise ValueError("Expected a nonnegative offset.")
        with fitz.open(self.files._readable(filename,".pdf")) as doc:
            if not 1<=page<=len(doc): raise ValueError("Page number outside document.")
            p=doc[page-1]
            def rect(r): return [round(float(v),1) for v in r]
            items=[]
            content=p.get_text("dict",flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
            for block in content["blocks"]:
                for line in block.get("lines",[]):
                    string="".join(s["text"] for s in line["spans"])
                    if query.lower() in string.lower():
                        items.append({"kind":"line","rect":rect(line["bbox"]),"text":string[:400]})
            if not query:
                items.extend({"kind":"image","rect":rect(img["bbox"])} for img in p.get_image_info())
                items.extend({"kind":"drawing","rect":rect(d["rect"])} for d in p.get_drawings())
            items.sort(key=lambda item:(item["rect"][1],item["rect"][0]))
            return {"page":page,"pages":len(doc),"bounds":rect(p.rect),"items":items[offset:offset+75],
                    "total":len(items),"next_offset":offset+75 if offset+75<len(items) else None}

    def crop_vector_pdf(self,filename,page,rect,output_filename):
        import fitz
        source=self.files._readable(filename,".pdf");out=self.files._path(output_filename,".pdf")
        if source==out or len(rect)!=4 or any(not math.isfinite(x) for x in rect): raise ValueError("Use a separate output and four finite coordinates.")
        with fitz.open(source) as doc, fitz.open() as cropped:
            if not 1<=page<=len(doc): raise ValueError("Page number outside document.")
            clip=fitz.Rect(rect)
            if clip.is_empty or not doc[page-1].rect.contains(clip): raise ValueError("Select a region within the page.")
            dest=cropped.new_page(width=clip.width,height=clip.height)
            dest.show_pdf_page(dest.rect, doc, page-1, clip=clip)
            with TemporaryDirectory(dir=self.files.workspace) as temp:
                f=Path(temp)/out.name;cropped.save(f,garbage=4,deflate=True);f.replace(out)
        return self.files._metadata(out)

    def compile_latex_table(self,filename,output_filename):
        source=self.files._readable(filename,".tex");out=self.files._path(output_filename,".pdf")
        body=source.read_text()
        if len(body)>30000 or "^^" in body or not body.strip().startswith(r"\begin{table}") or not body.strip().endswith(r"\end{table}"):
            raise ValueError("Provide only a LaTeX table environment up to 30000 characters.")
        commands=set(re.findall(r"\\([a-zA-Z]+)",body))
        allowed=set("begin end caption centering label hline cline toprule midrule bottomrule cmidrule addlinespace multicolumn multirow textbf textit texttt textrm textsc emph small footnotesize scriptsize normalsize tiny large Large resizebox linewidth textwidth columnwidth tabcolsep arraystretch raggedright raggedleft arraybackslash tabularnewline bfseries itshape hspace vspace quad qquad thinspace newline shortstack makecell mbox parbox textsuperscript textsubscript mathbf mathit mathrm mathcal mathbb text frac sqrt times cdot pm approx sim leq geq alpha beta gamma delta pi sigma mu rho theta lambda rightarrow leftarrow infty dots ldots cite ref".split())
        if commands-allowed: raise ValueError("Unsupported table command(s): "+", ".join(sorted(commands-allowed)))
        env_names=re.findall(r"\\(?:begin|end)\s*\{([a-zA-Z*]+)\}",body)
        if len(env_names)!=len(re.findall(r"\\(?:begin|end)\b",body)) or set(env_names)-{"table","tabular","tabular*","tabularx","array","center","small","minipage","tabbing"}:
            raise ValueError("Table contains an unsupported environment.")
        # Non-letter control symbols are limited to ordinary typesetting escapes.
        if any(c not in "\\%&_$#{} ,;:!|/()-[]" for c in re.findall(r"\\([^a-zA-Z])",body)):
            raise ValueError("Unsupported LaTeX control symbol.")
        preamble=r"""\documentclass{article}
\usepackage[margin=15mm]{geometry}
\usepackage{booktabs,array,tabularx,graphicx,amsmath}
\IfFileExists{multirow.sty}{\usepackage{multirow}}{}
\IfFileExists{makecell.sty}{\usepackage{makecell}}{}
\pagestyle{empty}
\begin{document}
"""
        with TemporaryDirectory(dir=self.files.workspace) as temp:
            tmp=Path(temp);(tmp/"table.tex").write_text(preamble+body+"\n\\end{document}\n")
            env={"PATH":str(PDFLATEX.parent)+":/usr/bin:/bin","LANG":"C.UTF-8","HOME":temp,"openin_any":"p","openout_any":"p","TEXMFOUTPUT":temp,"TEXINPUTS":str(HERE/"paper-deps/tex-addons")+":"}
            proc=subprocess.run([str(PDFLATEX),"-no-shell-escape","-interaction=nonstopmode","-halt-on-error","table.tex"],
                                cwd=tmp,env=env,timeout=25,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
            if proc.returncode: raise ValueError("pdfLaTeX: "+proc.stdout[-1300:])
            (tmp/"table.pdf").replace(out)
        return self.files._metadata(out)

