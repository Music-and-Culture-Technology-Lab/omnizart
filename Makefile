CHECK_SRC := ./omnizart


.PHONY: all
all: lint test

# --------------------------------------------------------------
# Linter
# --------------------------------------------------------------

.PHONY: lint
lint: check-ruff check-pylint

.PHONY: check-ruff
check-ruff:
	@echo "Checking with ruff..."
	@ruff check $(CHECK_SRC)

.PHONY: check-pylint
check-pylint:
	@echo "Checking with pylint..."
	@pylint --fail-under 9.5 --rcfile .config/pylintrc $(CHECK_SRC)

.PHONY: check-format
check-format:
	@echo "Checking format with ruff..."
	@ruff format --check $(CHECK_SRC)

.PHONY: format
format:
	@echo "Format code with ruff"
	@ruff format $(CHECK_SRC)

# --------------------------------------------------------------
# Unittest
# --------------------------------------------------------------

.PHONY: test
test:
	@echo "Run unit tests"
	@pytest --cov-fail-under=25 --cov-report=html --cov=omnizart tests

# --------------------------------------------------------------
# Other convenient utilities
# --------------------------------------------------------------

.PHONY: install
install:
	@./scripts/install.sh venv

.PHONY: install-dev
install-dev:
	@pip install -e ".[dev,docs]"
	@./scripts/gdrive.sh https://drive.google.com/file/d/10i8z1zH60a2coKEst47lELdkvZUmgd1b/view?usp=sharing
	@unzip resource.zip
	@mv resource/* tests/resource
	@rm -d resource
	@rm resource.zip

.PHONY: clean
clean:
	@rm -rf .venv/


.PHONY: build-docker
build-docker:
	docker build --network=host -t omnizart:dev ./
