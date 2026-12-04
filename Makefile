CONFIG ?= config/default.toml

# Output locations come from the config so that it stays the single source of truth.
toml = $(shell python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))[sys.argv[2]][sys.argv[3]])' $(CONFIG) $(1) $(2))
SITE     := $(call toml,output,site_dir)
TEMPLATE := $(call toml,output,template)
SRC      := $(wildcard src/pension_estimator/*.py)

.PHONY: all site test serve print-site clean

all: site

site: $(SITE)/index.html

$(SITE)/index.html: $(CONFIG) $(TEMPLATE) $(SRC) uv.lock
	uv sync --quiet
	uv run pension-estimator $(CONFIG)

test:
	uv run pytest -q

serve: site
	uv run python -m http.server -d $(SITE) 8000

print-site:
	@echo $(SITE)

clean:
	rm -rf $(SITE)
