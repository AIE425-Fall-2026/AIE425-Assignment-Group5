# Significance Weighting

The discounting formula is:

DS = s × min(n / β, 1)

Where:

- s is the original similarity score.
- n is the number of common ratings.
- β is the significance threshold.

The tested values are β = 5, 10, 20, and 40.

The implementation is included in the user-based and item-based collaborative filtering Python scripts. The validation results are used to select the appropriate threshold.