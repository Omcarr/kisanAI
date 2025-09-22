import pytesseract
from pdf2image import convert_from_path

def extract_text(pdf_file_path:str):  
    pages = convert_from_path(pdf_file_path)
    text = ""
    for page in pages:
        text += pytesseract.image_to_string(page) + "\n"
    return text