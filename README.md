# Confidence Measure for Treebank Annotation (`cm_annotation`)

Implementation of a confidence measure approach to detect and filter erroneous nodes in syntactic treebank annotations. Developed as part of my Bachelor's thesis in Computational Linguistics at Heinrich-Heine-Universität Düsseldorf.

- **Dataset:** Accessible via [TreeGrasp Resources (HHU)](https://hhu.de)
- **Python Version:** Python 3.8.10

## Dependencies

Install the required packages before running the scripts:

```bash
pip install discodop nbformat
```
*(Note: `math` is part of the Python standard library.)*

## Usage

### 1. Quick Dev Test vs. Full Dataset (`tempcode.py`)
* By default, `tempcode.py` runs evaluation across the full **6,660 sentences**. To run only on a smaller development test set, comment out **lines 247–250**.
* To specify a custom input file, update the input filename on **line 46** of `tempcode.py`.
* If you are testing directly on an already annotated input treebank (and do not want to generate synthetic errors), comment out **lines 69–142**, **line 148**, and everything **after line 160**.

### 2. Testing on Other Languages
To adapt the pipeline to a treebank in another language, update the corresponding input treebank paths/configurations in:
* `detail_approach.py` (**line 133**)
* `label_ranks.py` (**line 19**)

## Repository Structure
* `detail_approach.py` – Core confidence scoring and node filtering logic
* `label_ranks.py` – Label ranking calculations for syntactic constituents
* `tempcode.py` – Main execution script for error generation and evaluation
* `*.bracketed` – Sample bracketed treebank input/output files
