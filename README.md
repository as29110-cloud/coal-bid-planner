# Coal bid planner (Infrabay)

Live page: https://as29110-cloud.github.io/coal-bid-planner/

Predicts the likely lowest winning price at the next ECL coal e-auction for each mine, grade and size, with win chances and the highest profitable bid.

## Refresh before an auction
1. Put new ECL coal value sheet PDFs in `pdf/`, named `ECL_YYYY-MM-DD_PLATFORM_n.pdf` (pdf/ is not uploaded; the extracted text in `txt/` is).
2. Run `bash run_all.sh`. It runs pdftotext, parse2.py, model3.py (back-test), final.py (prices and win chances), build_page.py, then copies the page to `index.html`.
3. Commit and push. GitHub Pages updates the live page in about a minute.

Or just ask Claude: "Refresh the coal bid planner with the latest ECL results".

Data: 28,218 winning bids from 157 ECL auctions, June 2024 to 3 Dec 2026. The buyer price on the page is a placeholder; always type the real one.
