.PHONY: all pdf clean pages

all: pdf

pdf:
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

pages: pdf
	mkdir -p page_previews
	rm -f page_previews/page-*.png
	pdftoppm -png -r 160 main.pdf page_previews/page

clean:
	rm -f *.aux *.bbl *.blg *.brf *.log *.out *.toc *.lof *.lot
