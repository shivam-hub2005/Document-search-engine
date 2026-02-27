import PyPDF2
from docx import Document
from pptx import Presentation

class DocumentLoader:
    def load(self, uploaded_file):
        filename = uploaded_file.name.lower()

        if filename.endswith('.pdf'):
            return self.load_pdf(uploaded_file)
        elif filename.endswith('.docx'):
            return self.load_docx(uploaded_file)
        elif filename.endswith('.pptx'):
            return self.load_pptx(uploaded_file)
        elif filename.endswith('.ppt'):
            return self.load_ppt(uploaded_file)
        else:
            return "Unsupported file format"

    def load_pdf(self, uploaded_file):
        reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text

    def load_docx(self, uploaded_file):
        doc = Document(uploaded_file)
        return '\n'.join([para.text for para in doc.paragraphs])

    def load_pptx(self, uploaded_file):
        prs = Presentation(uploaded_file)
        text = ''
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + ' '
        return text

    def load_ppt(self, uploaded_file):
        # PPT support ke liye yahan add kar sakte hain
        return "PPT format support is not yet implemented."