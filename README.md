# Deadlock Win Predictor
By Taha, Jaeah, and Carter

This project builds a live-win predictor tool for Deadlock matches that estimates win probabilities as games unfold using player-level telemetry data across 180-second match intervals.  

#### Project Status: [Active]

[Report Link](https://docs.google.com/document/d/1EVoO3Jj0OtMh19BsfDLfTpi-PRivsbY0h-rNdzvAzrA/edit?usp=sharing)

## Overview

The Problem: Most players and analysts already recognize that a net worth lead correlates with winning. Yet, it is often unclear which concrete objectives or playstyles (such as boss damage, lane/neutral farm, denies, healing/damage mitigation, item timings, etc.) drive wins beyond soul/networth gaps. At the same time, raw Deadlock Parquet and JSON match data is large and deeply nested, making naive processing slow and error-prone. By combining resumable ingestion, cleaning, and 180-second temporal features, the project models live-win probability while surfacing high-leverage objectives and strategies over time. 

Target Audience: Deadlock players looking for data-backed objective priorities and macro/micro strategies, as well as data scientists and e-sports analysts building live-win probability and feature-attribution tools. 

## Getting Started

1. Clone this repo (see tutorial below).
2. Data processing/transformation scripts are kept in scripts/data_extraction.
3. Model development scripts are kept in scripts/modeling.

### Prerequisites

Libraries/technologies used:

- Python (3.12+)
- DuckDB
- Streamlit
- Pandas
- Jupyter
- LightGBM
- NumPy
- Polars
- Scikit-Learn

### Installation

Clone the GitHub repository and install dependencies:
```bash
git clone https://github.com/jaeahcodes/deadlock-win-predictor
cd deadlock-win-predictor
# Install dependencies
pip3 install -r requirements.txt
``` 

To extract cleaned and binned Deadlock match metadata, run (after cloning the repository): 
```bash
python3 scripts/data_extraction/extract_match_player_binned.py --target-matches 1000000
```
## Featured Deliverables

Win-Predictor Dashboard: in dashboard folder

## Contributing Members

[**Carter Pasternak**](https://github.com/McCrispy-gif)

[**Jaeah Kim**](https://github.com/jaeahcodes)

[**Taha Ziad**](https://github.com/tahaz)
