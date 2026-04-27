from reportlab.pdfgen.canvas import Canvas
import matplotlib.pyplot as plt
import numpy as np

class AutoPdfCreator:
    def __init__(self, filename):
        self.filename = filename

    def __enter__(self):
         self.fd = open(self.filename)
         return self 

    def __exit__(self, exc_type, exc_value, traceback):
         self.fd.close()

class PdfCreator(AutoPdfCreator):
    def __init__(self, filename):
        super().__init__(filename)
        self.canvas = Canvas(filename)

    def save(self):
        self.canvas.save()