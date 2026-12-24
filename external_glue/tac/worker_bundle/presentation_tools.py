"""Create a PowerPoint file from the model's structured slide content."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from file_tools import FileTools, FILENAME, _tool


SLIDES = {
    "type": "array",
    "minItems": 1,
    "maxItems": 50,
    "items": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "description": "Exact title text for this slide."},
            "body": {"type": "array", "maxItems": 50,
                     "items": {"type": "string"}, "description": "Text paragraphs in order."},
        },
        "required": ["title", "body"],
    },
}


class PresentationTools:
    specifications = [
        _tool("write_presentation", "Save a PowerPoint (.pptx) presentation to the task workspace.",
              {"filename": FILENAME, "slides": SLIDES}, ["filename", "slides"]),
    ]

    def __init__(self, workspace: Path):
        self.files = FileTools(workspace, None)

    def invoke(self, name, args):
        if name != "write_presentation":
            raise ValueError("Unknown presentation tool.")
        return self.write_presentation(**args)

    def write_presentation(self, filename, slides):
        from pptx import Presentation
        from pptx.util import Pt

        path = self.files._path(filename, ".pptx")
        if not isinstance(slides, list) or not 1 <= len(slides) <= 50:
            raise ValueError("Provide between 1 and 50 slides.")

        presentation = Presentation()
        for item in slides:
            title, body = item["title"], item["body"]
            if not isinstance(title, str) or not title.strip() or len(title) > 300:
                raise ValueError("Each slide needs a nonempty title of 300 characters or fewer.")
            if not isinstance(body, list) or len(body) > 50 or any(
                not isinstance(line, str) or len(line) > 2000 for line in body
            ):
                raise ValueError("Slide body must contain up to 50 text paragraphs of at most 2,000 characters each.")
            slide = presentation.slides.add_slide(presentation.slide_layouts[1])
            slide.shapes.title.text = title
            content = slide.placeholders[1].text_frame
            content.word_wrap = True
            for index, line in enumerate(body):
                paragraph = content.paragraphs[0] if index == 0 else content.add_paragraph()
                paragraph.text = line
                if len(body) > 8:
                    paragraph.font.size = Pt(max(7, min(20, 300 // len(body))))
                    paragraph.space_after = Pt(0)

        with NamedTemporaryFile(dir=path.parent, suffix=".pptx", delete=False) as temporary:
            pending = Path(temporary.name)
        try:
            from det_artifact import save_pptx_deterministic
            save_pptx_deterministic(presentation, pending)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
        return {"filename": path.name, "workspace_path": f"/workspace/{path.name}",
                "slides": len(presentation.slides), "bytes": path.stat().st_size}
