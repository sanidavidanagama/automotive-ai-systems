# Automotive AI Systems

This repository contains the source code for the Module: CM2602: Artificial Intelligence individual coursework report. It brings together three independent automotive AI problem-solving areas:

- Ontology engineering for an automotive motor domain, including OWL/RDF/RDFS content and SPARQL queries.
- Search algorithms for grid-based path finding.
- Anomaly detection for AMT behaviour using rule-based, fuzzy logic, and machine learning approaches.

## Table of Contents

- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running The Project](#running-the-project)
- [Ontology And SPARQL](#ontology-and-sparql)
- [Notes](#notes)
- [License](#license)

## Project Structure

- `ontology/` contains the automotive ontology in `automotive.rdf` and SPARQL queries in `ontology/sparql/`. The ontology can be opened in [Protégé](https://protege.stanford.edu/download/protege/4.3/installanywhere/Web_Installers/), and the `.rq` files can be executed with [Twinkle](http://ldodds.com/projects/twinkle/).
- `search/` contains a 6x6 maze search simulator with Iterative Deepening Depth First Search (IDDFS) and Best First Search.
- `anomaly_detection/` contains three AMT anomaly detection systems:
	- `rule-based/` for threshold-based expert rules.
	- `fuzzy-logic/` for fuzzy membership functions and fuzzy inference.
	- `ml-model/` for a Random Forest model with 5-fold cross validation.
	- `data/AMT_Anomaly_Dataset.csv` as the shared dataset.

## Installation

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone the repository:

    ```bash
    git clone https://github.com/sanidavidanagama/automotive-ai-systems.git
    cd automotive-ai-systems
    ```

3. Create the virtual environment:

    ```bash
    uv venv
    ```

4. Install the project dependencies:

    ```bash
    uv sync
    ```

## Running The Project

You can run the individual modules directly from the repository root.

### Search Algorithms

```bash
uv run search/main.py
```

This module generates random 6x6 mazes and compares IDDFS with Best First Search. It also evaluates three distance measures: Chebyshev, Euclidean, and Manhattan.

### Anomaly Detection

Rule-based system:

```bash
uv run anomaly_detection/rule-based/rule_based.py
```

Fuzzy logic system:

```bash
uv run anomaly_detection/fuzzy-logic/fuzzy_logic.py
```

Machine learning system:

```bash
uv run python anomaly_detection/ml-model/random_forest.py
```

The anomaly detection scripts evaluate the AMT dataset, report severity and action prediction metrics, and print sample predictions.

## Ontology And SPARQL

The `ontology/` folder contains an automotive motor ontology that can be explored in Protégé. The SPARQL queries in `ontology/sparql/` are intended to be run in Twinkle or any compatible SPARQL query tool.

## Notes

- The repository targets Python 3.11 or newer.
- All scripts assume they are executed from the repository root so relative paths resolve correctly.
- The anomaly detection modules share the same dataset, but each system follows a different reasoning style: expert rules, fuzzy inference, and machine learning.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for the full text.

