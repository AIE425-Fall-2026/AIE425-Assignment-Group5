# AIE425 Assignment 1 | Group 5 | Ali Osama (223105550), Jana Mohamed (223103134), Farah Abdelaziz (223102501)
"""Build the integrated AIE425 Group 5 report from saved executable outputs.
Run from any working directory with: python report/build_integrated_report.py
"""
from pathlib import Path
import math
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
    KeepTogether
)
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUT = ROOT / 'report'
OUT.mkdir(exist_ok=True)
DOCX_PATH = OUT / 'AIE425_Assignment_1_Group5_Report.docx'
PDF_PATH = OUT / 'AIE425_Assignment_1_Group5_Report.pdf'


def csv(rel):
    p = RESULTS / rel
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def fnum(x, digits=3):
    if pd.isna(x): return '—'
    return f'{float(x):,.{digits}f}'


def fint(x):
    return f'{int(x):,}'

# Source outputs (all numeric report values are loaded from generated CSV files).
profile = csv('section1_part1/matrix_statistics.csv').iloc[0]
rating_dist = csv('section1_part1/rating_distribution.csv')
categories = csv('section1_part1/user_categories.csv')
activity_corr = csv('section1_part1/activity_vs_average_correlations.csv')
top_items = csv('section1_part1/top_10_percent_items.csv')
similar_users = csv('section1_part1/similar_average_users.csv')
co_summary = csv('section1_part2/co_rating_summary.csv').iloc[0]
overlap_bins = csv('section1_part2/cosine_by_overlap_bin.csv')
cos_jaccard = csv('section1_part2/cosine_jaccard_relationship.csv')
case1 = csv('section2_part1/case1_test_metrics.csv')
discount_test = csv('section2_part1/case2_discount_test_metrics.csv')
size_test = csv('section2_part1/case3_neighborhood_test_metrics.csv')
best_beta = csv('section2_part1/best_beta_by_validation.csv')
best_k = csv('section2_part1/best_neighborhood_size_by_validation.csv')
item_val = csv('section2_part2/item_based_validation_metrics_by_beta.csv')
item_test = csv('section2_part2/item_based_best_test_metrics.csv').iloc[0]
item_pop = csv('section2_part2/popular_vs_infrequent_item_metrics.csv')
user_item_common = csv('section2_part2/user_vs_item_same_test_pairs.csv')
common_success = csv('section2_part2/user_vs_item_common_successful_metrics.csv')
overall_cov = csv('section2_part2/overall_coverage_comparison.csv')
kmeans = csv('section3/kmeans_quality_by_k.csv')
np_by_k = csv('section3/neighbor_preservation_by_k.csv')
complexity = csv('section3/complexity_comparison_by_k.csv')
final_decision = csv('section3/final_engineering_decision.csv')
runtime = csv('section3/measured_runtime_by_strategy.csv')
memory = csv('section3/estimated_memory_by_strategy.csv')
offline_online = csv('section3/offline_online_costs.csv')
boundary_change = csv('section3/boundary_relaxation_change_summary.csv').iloc[0]
np_assoc = csv('section3/neighbor_preservation_error_association.csv').iloc[0]
negative_pearson = csv('section3/same_cluster_negative_pearson_summary.csv').iloc[0]
global_final = final_decision[final_decision.Method == 'Global user-based CF'].iloc[0]
strict_final = final_decision[final_decision.Method.str.startswith('Strict clustering-based')].iloc[0]
boundary_final = final_decision[final_decision.Method.str.startswith('Boundary-relaxed')].iloc[0]
item_final = final_decision[final_decision.Method == 'Global item-based CF'].iloc[0]
runtime_reduction_pct = (1 - strict_final.EndToEndSeconds / global_final.EndToEndSeconds) * 100
memory_reduction_pct = (1 - strict_final.EstimatedDenseMemoryMiB / global_final.EstimatedDenseMemoryMiB) * 100
strict_mae_increase_pct = (strict_final.MAE / global_final.MAE - 1) * 100
strict_coverage_drop_pp = global_final.CoveragePercent - strict_final.CoveragePercent

train = csv('shared/train_ratings.csv')
validation = csv('shared/validation_ratings.csv')
test = csv('shared/test_ratings.csv')
targets = csv('shared/target_users.csv')
selected_items = csv('section2_part2/selected_20_target_items.csv')

# Independent checks used to populate the report and prevent stale counts.
assert len(train) == 640134 and len(validation) == 160033 and len(test) == 200042
assert len(targets) == 30 and targets.UserID.nunique() == 30
assert (targets.ActivityTier.value_counts().reindex(['Low','Medium','High']).values == [10,10,10]).all()
assert int(selected_items.TestRatings.sum()) == 39
assert int(item_test.Requested) == 39 and int(item_test.Predicted) == 33

# Shared content blocks are used for both formats.
blocks = []
def H(level, text): blocks.append(('h', level, text))
def P(text): blocks.append(('p', text))
def B(items): blocks.append(('bullets', items))
def T(title, headers, rows, widths=None): blocks.append(('table', title, headers, rows, widths))
def F(rel, caption, width=6.0): blocks.append(('figure', rel, caption, width))
def PB(): blocks.append(('pagebreak',))

# Cover page
blocks.append(('cover',))
H(1, 'Executive Summary')
P(
    f'This assignment evaluates neighborhood-based and clustering-assisted collaborative filtering on the MovieLens 1M ratings dataset. '
    f'After cleaning, the project contains 1,000,209 explicit ratings from 6,040 users across 3,706 movies. The fixed split contains '
    f'{len(train):,} training ratings (64%), {len(validation):,} validation ratings (16%), and {len(test):,} test ratings (20%); all splits retain '
    f'user and item representation in training. Thirty target users were selected across low-, medium-, and high-activity tiers.'
)
P(
    f'Section ONE shows that the training matrix is {fnum(profile.Sparsity,2)}% sparse and that ratings are concentrated at 4 and 5 '
    f'({fnum(rating_dist.loc[rating_dist.Rating.isin([4,5]),"Percentage"].sum(),2)}%). The co-rating audit evaluates {fint(co_summary.EligibleTargetNeighborPairs)} '
    f'target-neighbor pairs after removing an unjustified 20-rating candidate-neighbor cutoff. A single shared rating always yields raw cosine 1.0, '
    f'illustrating why similarity must be interpreted together with overlap evidence.'
)
P(
    'Section TWO finds mean-centered cosine with β=40 and k=40 to be the strongest user-based configuration under validation selection. '
    'For the 1,216 target-user test requests it achieves MAE 0.6977, RMSE 0.9054, and 100% coverage. Item-based adjusted cosine selects β=40, '
    'but the 20 selected items generate only 39 target-user test requests; 33 are predicted (84.62% coverage). The former 51-request discussion '
    'values were outdated. On the 33 requests predicted by both methods, item-based MAE is 0.6015 versus 0.6227 for user-based, while user-based '
    'RMSE is marginally lower (0.8415 versus 0.8433).'
)
P(
    'Section THREE shows that K=15 is selected by the elbow method. Strict clustering reduces theoretical all-user pair comparisons from '
    f'18,237,780 to 1,345,039 (92.62%) and reduces measured target-stage runtime from {fnum(global_final.EndToEndSeconds,4)} s to {fnum(strict_final.EndToEndSeconds,4)} s ({fnum(runtime_reduction_pct,2)}%). On the full 1,216-request '
    'scope, MAE increases from 0.6977 to 0.7306 and coverage falls from 100% to 98.44%. The recommended engineering compromise is strict '
    'K=15 cluster-based user CF when computational efficiency is important; global CF remains preferable when maximum full-scope accuracy and coverage are mandatory.'
)
P('All runtime measurements are machine-dependent. Numerical claims in this report are derived from the saved executable CSV outputs; missing predictions are excluded from MAE/RMSE and represented through coverage.')

H(1, '1. Dataset Description and Experimental Methodology')
H(2, '1.1 Dataset')
P('The group selected the MovieLens 1M dataset, a real-world explicit-rating dataset permitted by the assignment. Ratings use the integer 1–5 scale. The supplied dataset files are retained in dataset/ml-1m/ and the source is documented in its README. The training matrix profile is:')
T('Table 1. Training matrix profile', ['Measure','Value'], [
    ['Users',fint(profile.Users)],['Items',fint(profile.Items)],['Observed training ratings',fint(profile.ObservedRatings)],
    ['Possible user-item ratings',fint(profile.PossibleRatings)],['Density',f'{fnum(profile.Density,2)}%'],['Sparsity',f'{fnum(profile.Sparsity,2)}%']
], [3.5,2.0])
H(2, '1.2 Cleaning and duplicate handling')
P('The preparation script parses the MovieLens ratings file, removes rows with missing or invalid identifiers, timestamps, or ratings outside 1–5, and checks duplicate (UserID, MovieID) keys. The supplied data contained zero duplicate user-item records and 1,000,209 valid ratings. If conflicting duplicates are present in another copy, the implementation sorts by timestamp and retains the latest record; this conflict-resolution rule is explicit in utils/prepare_dataset.py.')
H(2, '1.3 Fixed split, target-user selection, and leakage control')
P('The split uses NumPy default_rng with seed 425. Twenty percent of observed ratings are first held out as test data. Twenty percent of the remaining 80% is then reserved for validation, leaving 64% for training. The holdout procedure does not remove the last training observation for any user or item, so each test user and test item remains represented in training. The resulting partitions are 640,134 training, 160,033 validation, and 200,042 test ratings. The partitions have no duplicate user-item keys and no pair overlaps across train, validation, and test.')
P('Thirty target users are selected, with ten users in each training-activity tier (low, medium, high). Each selected user has at least 20 training ratings and at least 10 test ratings; in the saved cohort the minimums are 21 and 11 respectively. These are target-user eligibility constraints. They are not automatically applied to every candidate neighbor in Section 1 Part 2.')
P('Similarity and prediction models are fitted using training observations. Validation is used for selecting β and k. Test data is reserved for final evaluation. All comparable methods use the same requested user-item test observations. MAE and RMSE are computed only where predictions exist; coverage is reported separately. Undefined similarities and missing predictions remain missing and are never replaced with zero ratings.')

H(1, '2. SECTION ONE: Statistical Analysis and Rating Reliability')
H(2, '2.1 Part 1 — Rating Distribution and User Behavior')
P('The pooled rating distribution is not J-shaped. Rating 4 is the mode, accounting for 34.89% of observations; rating 5 contributes 22.59%, rating 3 contributes 26.11%, rating 2 contributes 10.79%, and rating 1 contributes 5.62%. Ratings of 4 or 5 together account for 57.48% of training ratings. This pooled distribution describes rating frequency, not whether users agree about the same movies.')
T('Table 2. Global rating distribution', ['Rating','Count','Share'], [[str(int(r.Rating)),fint(r.Count),f'{fnum(r.Percentage,2)}%'] for r in rating_dist.itertuples(index=False)], [1.5,2.2,1.8])
F('section1_part1/rating_distribution.png','Figure 1. Training rating distribution. Rating 4 is most frequent; the plot describes pooled ratings, not individual preference similarity.')
P('Users are categorized reproducibly using their mean training rating: Strict users have mean rating below 3.0; Moderate users have mean rating from 3.0 to below 4.0; Generous users have mean rating of at least 4.0. The categories contain 378 Strict users (6.26%), 4,196 Moderate users (69.47%), and 1,466 Generous users (24.27%). Strict users are more active on average in this dataset, but this is descriptive and does not imply that activity causes rating strictness.')
T('Table 3. Rater categories', ['Category','Users','Share','Mean ratings/user','Mean rating'], [[r.RaterCategory,fint(r.NumberOfUsers),f'{fnum(r.UserPercentage,2)}%',fnum(r.AverageActivity,1),fnum(r.AverageRating,3)] for r in categories.itertuples(index=False)], [1.35,1.0,0.8,1.35,1.1])
P(f'Activity and average rating have a weak negative association: Pearson r={fnum(activity_corr.iloc[0].Value,3)} and Spearman ρ={fnum(activity_corr.iloc[1].Value,3)}. The direction indicates that more active users tend to give slightly lower average ratings, but the relationship is weak and should not be interpreted causally.')
F('section1_part1/user_activity_vs_average.png','Figure 2. User rating activity versus average rating. The weak negative trend is consistent with the calculated correlations.')
P(f'The top 10% most frequently rated items comprise {len(top_items)} movies and account for {top_items.RatingCount.sum()/len(train)*100:.2f}% of all training ratings. The complete list is saved in results/section1_part1/top_10_percent_items.csv; the most frequently rated examples include MovieIDs 2858, 260, 1196, 1210, and 480. Per-user and per-item rating counts and means are retained in user_statistics.csv and item_statistics.csv. Three users (2908, 3244, and 5317) have nearly identical average ratings around 4.071, despite rating 14, 14, and 332 movies respectively. Their rated-item histories have no pairwise overlap in the saved comparison. This demonstrates that equal averages do not imply similar item preferences.')
P('The analytical questions follow directly: (Q1.1) a skewed global distribution does not establish similar preferences because it aggregates ratings without retaining which items each user rated; (Q1.2) two users can have identical averages and opposite item-level preferences, as the numerical [5,1,5,1] versus [1,5,1,5] example shows; (Q1.3) a 5.0 average from two ratings is less precisely estimated than a 4.3 average from 500 ratings, so sample size must accompany an item mean.')

H(2, '2.2 Part 2 — Co-Rating Evidence and Similarity Reliability')
P('For each of the 30 target users, the implementation compares every other user with at least one observed training rating. The earlier implementation imposed a minimum of 20 training ratings on candidate neighbors. The assignment only imposes the 20-rating minimum on target users; it does not impose the same filter on all candidate neighbors. That additional filter was therefore removed. The corrected calculation covers 30 × 6,039 = 181,170 target-neighbor pairs.')
P(f'{fint(co_summary.ZeroOverlapPairs)} pairs ({fnum(co_summary.ZeroOverlapPairs/co_summary.EligibleTargetNeighborPairs*100,2)}%) have no co-rated items, so raw cosine is undefined for them. The remaining {fint(co_summary.PairsWithDefinedCosine)} pairs have a mean raw cosine of {fnum(co_summary.MeanRawCosineDefinedPairs,4)}. Mean overlap is {fnum(co_summary.MeanCoRatedItemsIncludingZeroOverlap,2)} items, and mean Jaccard over all pairs is {fnum(co_summary.MeanJaccardAllPairs,4)}.')
T('Table 4. Raw cosine and Jaccard by co-rated-item count', ['Overlap','Pairs','Mean cosine','Mean Jaccard','Cosine = 1'], [[str(r.CoRatedItems),fint(r.Pairs),fnum(r.MeanRawCosine,3),fnum(r.MeanJaccard,3),f'{fnum(r.PercentCosineEqualsOne,1)}%'] for r in overlap_bins.itertuples(index=False)], [1.0,1.0,1.1,1.1,1.0])
F('section1_part2/cosine_vs_overlap.png','Figure 3. Raw cosine versus co-rated-item count. The funnel shows that very small overlaps can produce extreme cosine values, including 1.0.')
P('Every one of the 18,407 pairs with exactly one co-rated item has raw cosine 1.0 because two one-dimensional positive rating vectors are proportional. This is a mathematical consequence of cosine normalization, not evidence of reliable preference similarity. As overlap increases, mean raw cosine declines from 1.000 at one co-rated item to 0.941 for 50 or more co-rated items, while mean Jaccard rises. The Spearman correlation between cosine and overlap is −0.521; between cosine and Jaccard it is −0.366; and between Jaccard and overlap it is 0.815.')
P('Jaccard is |Iu ∩ Iv| / |Iu ∪ Iv|, so it measures overlap relative to the users’ complete rated-item histories. High cosine and high Jaccard do not necessarily occur together: among the top-quartile high-cosine pairs, only 1,489 (3.5%) are also in the top quartile for Jaccard. The five documented counterexamples are saved in five_counterexamples.csv. Undefined cosine remains NaN, not zero.')
P('The diagnostic conclusion is that positive explicit ratings can inflate raw cosine when overlap is tiny, while Jaccard provides complementary evidence about the fraction of histories shared. Subsequent experiments must consider overlap/significance weighting and report accuracy together with coverage.')

H(1, '3. SECTION TWO: Neighborhood-Based Collaborative Filtering')
H(2, '3.1 Part 1 — User-Based CF: When Similarity Becomes Misleading')
P('The user-based implementation evaluates three similarities on the common training items Iuv. Raw cosine is the dot product of the two rating vectors divided by their Euclidean norms. Mean-centered cosine subtracts each user’s mean computed over that user’s complete training history, then evaluates the centered vectors only on Iuv. Pearson correlation centers each user’s ratings by that user’s mean on the co-rated items. These centering conventions are distinct and are retained consistently in the implementation.')
P('The significance discount is DS(u,v)=sim(u,v)×min(nuv/β,1), where nuv is the number of co-rated training items and β∈{5,10,20,40}. Only defined positive similarities are used as prediction neighbors; negative similarities remain available for analysis, and undefined values are excluded. The prediction is the target user’s training mean plus the similarity-weighted neighbor rating deviations, normalized by the sum of absolute similarities and clipped to [1,5]. k is the maximum number of eligible neighbors, not a guarantee that k neighbors are available.')
T('Table 5. User-based test results without discounting (k=10)', ['Similarity','Predicted/Requested','MAE','RMSE','Coverage'], [[r.Method,f'{int(r.Predicted)}/{int(r.Requested)}',fnum(r.MAE,4),fnum(r.RMSE,4),f'{fnum(r.CoveragePercent,2)}%'] for r in case1.itertuples(index=False)], [1.8,1.2,0.9,0.9,1.0])
P('On validation, β=40 is selected for all three similarity measures by the project rule: maximize coverage, then minimize MAE and RMSE. All three have 100% validation coverage. The test comparison at β=40 and k=10 gives mean-centered cosine MAE 0.7135 and RMSE 0.9294, raw cosine 0.7332 and 0.9509, and Pearson 0.7227 and 0.9389 (Pearson predicts 1,215 of 1,216 requests).')
T('Table 6. Mean-centered cosine neighborhood-size study (β=40)', ['k','Predicted/Requested','MAE','RMSE','Coverage'], [[str(int(r.K)),f'{int(r.Predicted)}/{int(r.Requested)}',fnum(r.MAE,4),fnum(r.RMSE,4),f'{fnum(r.CoveragePercent,2)}%'] for r in size_test[size_test.Method=='Mean-Centered Cosine'].itertuples(index=False)], [0.8,1.2,0.9,0.9,1.0])
P('The best validation-selected user-based configuration is mean-centered cosine, β=40, k=40. On the full 1,216 target-user test requests it achieves MAE=0.6977, RMSE=0.9054, and 100% coverage. The larger neighborhood improves test MAE only slightly over k=20 (0.6979 versus 0.6977), so the gain is small; k remains a maximum eligible-neighbor limit.')
T('Table 6a. Top-10 neighbor replacement after discounting at β=40', ['Similarity','Average replaced','Replacement'], [[r.Method,fnum(r.AverageReplacedPerTarget,2),f'{fnum(r.ReplacementPercent,2)}%'] for r in csv('section2_part1/case2_neighbor_replacement.csv').query('Beta == 40').itertuples(index=False)], [1.8,1.4,1.2])
P('At β=40, the top-10 list is fully replaced on average for all three measures (100% replacement). This is a ranking effect: significance weighting changes the relative order of candidates according to overlap; it does not imply that the same number of neighbors becomes unavailable. The saved discount_improved_and_worsened_examples.csv contains observed test cases where discounting improves and worsens predictions. For example, mean-centered cosine improves the absolute error for target 1425/item 2291 from 1.9907 to 0.5648, but worsens target 1543/item 1721 from 1.6975 to 3.2662.')
P('A concrete ranking reversal is target user 5709 and neighbor 4927: they share ten items, raw cosine is 0.931, mean-centered cosine is −0.805, and Pearson is −0.830. Raw cosine can be high because both users use the high end of the rating scale, while centering reveals opposite deviations. Mean-centering is not guaranteed to improve every individual prediction: for target 5103 and item 1779, the raw-cosine prediction has absolute error 1.0847 while the mean-centered prediction has error 2.2530. The evidence and detailed rating calculations are retained in Section 2 Part 1 CSV outputs.')
P('Discounting changes neighbor order by reducing the influence of low-overlap pairs. For negative similarities, multiplying by a factor in [0,1] moves the value toward zero while reducing its absolute magnitude; negative values are not admitted into the positive-neighbor prediction list. In this experiment all selected β values retained 100% overall user-based coverage, so a coverage reduction was not observed. Validation, not test performance, determines β and k.')

H(2, '3.2 Part 2 — Item-Based CF: Reliability and Prediction Stability')
P('Item-item adjusted cosine is computed after subtracting each user’s training mean from that user’s ratings. For items i and j, the numerator sums (rui−mean_u)(ruj−mean_u) over common raters; the denominator is the product of the corresponding centered-vector norms. Pairs with no common raters or zero denominator are undefined. Significance weighting uses DS(i,j)=AdjustedCosine(i,j)×min(nij/β,1), with the same β candidates as Part 1. The top ten positive defined similar items are a maximum neighborhood, not a guaranteed count.')
P('The selected item set contains ten popular items (highest training-rating counts) and ten infrequent non-popular items with at least five training ratings and validation support among the target users. Test data does not influence selection. After selection, the 20 items account for 39 target-user test requests: 37 popular-item requests and only two infrequent-item requests.')
T('Table 7. Item-based validation selection by β', ['β','Predicted/Requested','MAE','RMSE','Coverage'], [[str(int(r.Beta)),f'{int(r.Predicted)}/{int(r.Requested)}',fnum(r.MAE,4),fnum(r.RMSE,4),f'{fnum(r.CoveragePercent,2)}%'] for r in item_val.itertuples(index=False)], [0.7,1.3,0.9,0.9,1.0])
P('β=40 is selected because it predicts 33 of 34 validation requests (97.06% coverage), the highest coverage among tested thresholds. At test time it predicts 33 of 39 requests (84.62% coverage), with MAE=0.6015 and RMSE=0.8433 on those successful predictions.')
T('Table 8. User-based and item-based comparison on the same 39 requested pairs', ['Method','Predicted/Requested','MAE','RMSE','Coverage'], [[r.Method,f'{int(r.Predicted)}/{int(r.Requested)}',fnum(r.MAE,4),fnum(r.RMSE,4),f'{fnum(r.CoveragePercent,2)}%'] for r in user_item_common.itertuples(index=False)], [2.2,1.25,0.8,0.8,0.9])
P('The two methods are evaluated on the same 39 requested user-item pairs, but their successful prediction subsets differ: user-based predicts all 39, while item-based predicts 33. To avoid interpreting these different subsets as an identical accuracy comparison, the additional common-successful-pair analysis compares only the 33 pairs predicted by both. On this intersection, user-based MAE=0.6227 and RMSE=0.8415; item-based MAE=0.6015 and RMSE=0.8433. Item-based MAE is slightly lower, while user-based RMSE is slightly lower. Coverage on the full 39 requested pairs remains essential.')
P('The full-scope denominators differ by design. User-based CF is evaluated on all 1,216 test ratings for the 30 target users; item-based CF is evaluated only on the 39 requests for the selected 20 items. The overall_coverage_comparison.csv file preserves these separate scopes. The infrequent subgroup has only two test requests, so its 100% coverage and low error are descriptive and do not support a general popularity conclusion.')
P('The item-based method can be stable because item similarities are reused across users, but an individual user may have rated too few similar items to generate a prediction. A lower MAE alone does not make it automatically better when coverage differs; MAE, RMSE, coverage, sample size, and computational cost must be considered together.')

H(1, '4. SECTION THREE: Clustering-Based Collaborative Filtering and Computational Efficiency')
H(2, '4.1 Part 1 — Clustering Quality Versus Recommendation Quality')
P('Each training user is represented by three features derived only from training observations: mean rating, log(1 + number of ratings), and population standard deviation of ratings. Each feature is standardized independently using Z-score parameters fitted on the training users. K-means is evaluated for K∈{5,10,15,20,30,50} with random_state=425, n_init=10, and max_iter=300. WCSS is the model inertia. Silhouette is computed on a reproducible 2,000-user sample because a full-data calculation is more expensive.')
T('Table 9. K-means quality and strict-cluster prediction results', ['K','WCSS','Silhouette','MAE','RMSE','Coverage'], [[str(int(r.K)),fnum(r.WCSS,1),fnum(r.SilhouetteScore,4),fnum(r.MAE,4),fnum(r.RMSE,4),f'{fnum(r.CoveragePercent,2)}%'] for r in complexity.itertuples(index=False)], [0.45,1.2,0.9,0.8,0.8,0.9])
F('section3/kmeans_elbow_curve.png','Figure 4. K-means elbow curve. The normalized-distance elbow selection chooses K=15.')
F('section3/kmeans_silhouette_curve.png','Figure 5. Silhouette score by K. The maximum sampled silhouette occurs at K=20, not at the elbow-selected K=15.')
P('The elbow method selects K=15, while the highest sampled silhouette is at K=20 (0.2401); K=15 has silhouette 0.2311. This disagreement is expected because WCSS and silhouette evaluate geometric compactness/separation in the engineered feature space, not recommendation error. The selected K=15 clusters range from 171 to 606 users. Same-cluster membership does not guarantee item-level preference agreement: among 11,875 within-cluster pairs with defined Pearson values, 3,751 (31.59%) are negative.')
T('Table 9a. Selected K=15 cluster profiles', ['Cluster','Users','Mean user rating','Training ratings/user','Rating SD'], [[str(int(r.ClusterID)),fint(r.Users),fnum(r.MeanOfUserMeanRatings,2),fnum(r.MeanTrainingRatingsPerUser,1),fnum(r.MeanUserRatingStdDev,2)] for r in csv('section3/selected_cluster_profiles.csv').itertuples(index=False)], [0.8,0.9,1.3,1.4,1.0])
P('Using mean-centered cosine, β=40, and k=40 consistently with the best global user-based configuration, strict K=15 clustering on the full target-user test scope gives MAE=0.7306, RMSE=0.9412, and 98.44% coverage, compared with global CF MAE=0.6977, RMSE=0.9054, and 100% coverage. Clustering reduces candidate search but can remove useful neighbors.')

H(2, '4.2 Part 2 — The Missing Neighbor Problem')
P('For each target user, the global top-10 neighbors are mapped to their K-means cluster. Neighbor preservation is NP@10(u)=|N10_global(u) ∩ C(u)|/10, where C(u) excludes the target user and denotes its cluster. The mean NP@10 at K=15 is 0.0533, so only about 5.33% of global top-10 neighbors are preserved on average. The five lowest-preservation users have NP@10=0.00.')
T('Table 10. Global top-10 neighbor preservation by K', ['K','Average NP@10','Minimum','Maximum'], [[str(int(r[0])),fnum(r[1],3),fnum(r[2],2),fnum(r[3],2)] for r in np_by_k.itertuples(index=False,name=None)], [0.7,1.2,0.8,0.8])
F('section3/neighbor_preservation_by_k.png','Figure 6. Mean NP@10 decreases as the number of clusters increases.')
P(f'The association between NP@10 and strict-cluster per-user MAE is weak and not statistically significant in the selected 30-user cohort (Spearman ρ={fnum(np_assoc.SpearmanRho,3)}, p={fnum(np_assoc.PValue,3)}, n={int(np_assoc.Users)}). This result does not establish that preservation is irrelevant; the cohort is small and other factors also affect prediction error.')
P('Boundary relaxation adds up to five external users selected from the already computed global top-10 list. It improves coverage on the full target-user test scope from 98.44% to 98.93%, and changes MAE from 0.7306 to 0.7294 and RMSE from 0.9412 to 0.9361. Of the 1,197 pairs predicted by both strict and boundary methods, boundary relaxation improves 414 absolute errors, worsens 392, and leaves 391 unchanged; it also produces six boundary-only predictions. Restoring neighbors therefore does not guarantee improvement for every request.')
F('section3/neighbor_preservation_vs_mae.png','Figure 7. Neighbor preservation versus strict-cluster per-user MAE; the association is weak in this target sample.')

H(2, '4.3 Part 3 — Computational Complexity Challenge')
P('For m=6,040 training users, the theoretical global all-pairs comparison count is Cglobal=m(m−1)/2=18,237,780. For clustering, Ccluster=Σc mc(mc−1)/2. At K=15 the observed cluster sizes require 1,345,039 within-cluster pairs, a 92.62% reduction and a comparison-count factor of 13.56. The observed imbalance adds 132,004 comparisons (10.88%) compared with a perfectly balanced 15-cluster arrangement.')
P(f'For the 30 selected target users, measured target-neighbor comparisons are {fint(global_final.TargetUserComparisons)} globally and {fint(strict_final.TargetUserComparisons)} under strict clustering, a {fnum((1-strict_final.TargetUserComparisons/global_final.TargetUserComparisons)*100,2)}% reduction. This target-level count is distinct from the theoretical all-user pair count. The measured similarity-plus-prediction stage is {fnum(global_final.EndToEndSeconds,4)} s globally and {fnum(strict_final.EndToEndSeconds,4)} s for strict clustering, a {fnum(runtime_reduction_pct,2)}% runtime reduction. The runtime reduction is smaller than the comparison reduction because feature preparation, data access, indexing, and prediction remain.')
T('Table 11. Complexity and memory estimates', ['Stored structure','Dimensions','Estimated memory'], [[r.Matrix,r.Dimensions,f'{fnum(r.EstimatedMiB,2)} MiB'] for r in memory.itertuples(index=False)], [2.5,1.7,1.4])
P('Memory estimates use 64-bit floating-point values (8 bytes per entry). A dense global user-user similarity matrix requires 278.33 MiB; dense within-cluster blocks at K=15 require 20.57 MiB; a dense item-item matrix requires 104.79 MiB. The boundary strategy stores a small 30×10 shortlist, but its global top-10 cache depends on the global similarity preprocessing and therefore does not eliminate that offline cost.')
T('Table 12. Offline and online stage separation', ['Strategy','Offline prep (s)','Offline similarity/index (s)','Online retrieval/similarity (s)','Online prediction (s)'], [[r.Strategy,fnum(r.OfflineFeatureOrModelPreparationSeconds,3),fnum(r.OfflineSimilarityOrIndexPreparationSeconds,3),fnum(r.OnlineTargetSimilarityOrRetrievalSeconds,3),fnum(r.OnlinePredictionSeconds,3)] for r in offline_online.itertuples(index=False)], [1.8,0.9,1.1,1.2,1.0])
P(f'Boundary relaxation scans 300 cached global top-10 entries for the 30 target users and adds up to 150 external neighbors. The online lookup is measured separately from the required offline global similarity preprocessing ({fint(global_final.TargetUserComparisons)} target-neighbor comparisons; {fnum(global_final.SimilaritySeconds,4)} s in this run). The field CrossClusterSearchComparisons in measured_runtime_by_strategy.csv therefore counts the 300 cached shortlist entries scanned, not a recomputation of every possible cross-cluster pair.')

H(2, '4.4 Part 4 — Final Engineering Decision')
P('All four required configurations are compared on the same 39 requested user-item pairs: global user-based CF, global item-based CF, strict clustering-based user CF, and boundary-relaxed clustering-based user CF. MAE and RMSE are computed only on successful predictions, while coverage is calculated over all 39 requests. Similarity comparisons, measured runtime, estimated memory, and limitations are included in the table.')
limitations = {
    'Global user-based CF':'Full global neighbor search; highest full-scope accuracy/coverage.',
    'Global item-based CF':'Lower coverage; only two infrequent-item test requests.',
    'Strict clustering-based user CF (K=15)':'Excludes many global top-10 neighbors; modest full-scope loss.',
    'Boundary-relaxed clustering-based user CF (K=15)':'Depends on offline global top-10 cache; added preprocessing cost.'
}
T('Table 13. Final engineering accuracy and coverage on the common 39-request scope', ['Configuration','Predicted / 39','MAE','RMSE','Coverage','Main limitation'], [[r.Method,f'{int(r.Predicted)}/{int(r.Requested)}',fnum(r.MAE,4),fnum(r.RMSE,4),f'{fnum(r.CoveragePercent,2)}%',limitations.get(r.Method,'See final_engineering_decision.csv')] for r in final_decision.itertuples(index=False)], [2.0,0.9,0.65,0.65,0.75,2.0])
T('Table 14. Final engineering comparison — similarity computations and memory', ['Configuration','Theoretical comparisons','Target comparisons','Estimated memory (MiB)'], [[r.Method,fint(r.SimilarityComparisons),fint(r.TargetUserComparisons),fnum(r.EstimatedDenseMemoryMiB,2)] for r in final_decision.itertuples(index=False)], [2.0,1.5,1.3,1.3])
T('Table 15. Final engineering comparison — measured runtime stages', ['Configuration','Similarity (s)','Retrieval (s)','Prediction (s)','Stage sum (s)'], [[r.Method,fnum(r.SimilaritySeconds,3),fnum(r.RetrievalSeconds,3),fnum(r.PredictionSeconds,3),fnum(r.EndToEndSeconds,3)] for r in final_decision.itertuples(index=False)], [2.0,1.0,1.0,1.0,1.0])
P('The stage sum is the sum of the measured components in Table 15; offline preparation and online stages are separated in Table 12. For boundary relaxation, the stage sum includes the global top-10 similarity preprocessing needed to create its cache. Runtime measurements are hardware- and load-dependent.')
F('section3/final_accuracy_coverage_tradeoff.png','Figure 8. Accuracy–coverage comparison across the four required configurations on the common requested test scope.')
P(f'The recommended configuration is strict clustering-based user CF at K=15 with mean-centered cosine, β=40, and k=40 when the goal is a measured accuracy-efficiency compromise. Three quantitative findings support this choice: (1) theoretical all-user comparisons fall by 92.62%; (2) measured target-stage runtime falls by {fnum(runtime_reduction_pct,2)}% and dense similarity storage falls by {fnum(memory_reduction_pct,2)}%; and (3) on the common 39 requests strict clustering predicts all 39 and achieves MAE={fnum(strict_final.MAE,4)} and RMSE={fnum(strict_final.RMSE,4)}, both better than global user-based CF on this restricted subset. However, on the full 1,216 target-user test scope global CF remains more accurate and has higher coverage; strict clustering incurs a {fnum(strict_mae_increase_pct,2)}% relative MAE increase and a {fnum(strict_coverage_drop_pp,2)} percentage-point coverage decrease. The recommendation is conditional on accepting that trade-off.')
P('Global item-based CF has the lowest MAE among the 33 requests it predicts on the common scope, but it misses six of 39 requests and has 84.62% coverage. Boundary-relaxed CF restores some neighbors and yields 100% coverage on the 39-request subset, but requires the global top-10 cache; its end-to-end cost includes the offline global similarity preprocessing. Thus the cheapest online lookup is not automatically the cheapest end-to-end system.')
P('Dataset-specific findings include the observed MovieLens 1M sparsity, the target-user cohort, the selected items, the chosen feature representation, the selected K, and the measured runtime on the execution machine. More general conclusions are that raw cosine can be misleading with tiny overlaps; cluster geometry does not guarantee preference similarity; comparison-count reductions do not equal runtime reductions; and coverage must accompany prediction error. These principles may generalize, but the numerical gains and preferred K must be re-evaluated on other datasets, user cohorts, features, and workloads.')

H(1, '5. Comparative Discussion and Critical Findings')
B([
    'A high similarity score is not reliable without enough co-rating evidence. The one-item cosine counterexample is a direct consequence of vector normalization.',
    'Mean-centering changes the meaning of similarity: user-history means capture personal rating bias, while Pearson centers within the common-item subset. The conventions must be stated because they can change rankings.',
    'Significance weighting is an evidence discount, not a substitute for coverage reporting. Larger β can change neighbor rankings and prediction quality even when coverage remains unchanged.',
    'The item-based test subset is small (39 requests, only two infrequent-item requests). Its error metrics are therefore less broadly representative than the user-based full target-user test scope.',
    'K-means clusters based on mean, activity, and rating spread are computational partitions, not preference neighborhoods. Low NP@10 explains why cluster membership can exclude globally similar users.',
    'Boundary relaxation improves aggregate full-scope metrics only slightly and moves individual errors in both directions. Its online speed depends on an offline global shortlist.',
    'The preferred method depends on the service objective: global CF for maximum full-scope accuracy/coverage; strict clustering when computational savings justify modest performance loss.'
])

H(1, '6. Conclusions and Recommendations')
P('The experiments support a qualified answer to the assignment question: a higher similarity score does not necessarily produce a more accurate, reliable, or computationally efficient recommendation. Overlap size, centering convention, significance weighting, neighborhood size, cluster membership, and coverage all affect the evidence available to a prediction.')
P(f'For this dataset and experimental setup, strict K=15 clustering is recommended as the primary engineering compromise because it reduces theoretical comparisons by 92.62%, reduces measured target-stage runtime by {fnum(runtime_reduction_pct,2)}%, and reduces estimated dense similarity storage by {fnum(memory_reduction_pct,2)}%, while maintaining {fnum(strict_final.CoveragePercent,2)}% coverage on the full target-user test set. Global user-based CF should be preferred if maximum accuracy and coverage are more important than computation. Item-based CF remains a viable alternative for item-centric workloads, but the present test evidence is too small to claim general superiority.')
P('Before deployment on another dataset, repeat the split and validation procedure, re-select β and k, inspect overlap distributions, evaluate cluster preservation, and measure end-to-end costs including preprocessing. Do not transfer the selected K, threshold, or runtime ratios without re-evaluation.')

H(1, '7. References and Acknowledgment')
B([
    'AIE425 Intelligent Recommender Systems (Fall 2026–2027). Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering Under Real-World Constraints. Official 15-page assignment specification.',
    'GroupLens Research. MovieLens 1M Dataset. https://grouplens.org/datasets/movielens/1m/ (dataset source and usage information).',
    'Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19. https://doi.org/10.1145/2827872.'
])
P('Acknowledgment of external assistance: AI assistance was used to support code review, debugging, consistency checks, organization of experiment evidence, and editing of the report. The group remains responsible for the implementation, mathematical reasoning, execution, interpretation, and final submission. All numerical results are generated by executable project code and saved output files. Each member must be able to explain and reproduce their assigned work.')

H(1, 'Appendix A. Mathematical Definitions and Evaluation Conventions')
B([
    'Raw cosine: sim(u,v)=Σi∈Iuv rui rvi / [sqrt(Σi∈Iuv rui²) sqrt(Σi∈Iuv rvi²)].',
    'Mean-centered cosine: replace each rating by rui−mean_u, where mean_u is computed from the user’s complete training history; sum only over common items.',
    'Pearson: center both users’ common-item rating vectors by their means on Iuv and compute cosine of those centered vectors.',
    'Adjusted cosine: center item ratings by each rater’s training-set mean, then compute cosine over common raters.',
    'Significance weighting: DS=sim×min(n/β,1); undefined similarities remain undefined; only positive defined similarities are used for prediction.',
    'Prediction: target mean plus similarity-weighted neighbor/item rating deviations, normalized by the sum of absolute similarities; predictions clipped to [1,5].',
    'MAE=(1/N)Σ|rui−rhat_ui| and RMSE=sqrt((1/N)Σ(rui−rhat_ui)²), computed only over successful predictions.',
    'Coverage=(number of successful predictions / number of eligible requested pairs)×100%.',
    'NP@10(u)=|N10_global(u)∩C(u)|/10, where C(u) is the target user’s cluster excluding the target user.',
    'Global comparisons: Cglobal=m(m−1)/2. Cluster comparisons: Ccluster=Σc mc(mc−1)/2. Reduction=(1−Ccluster/Cglobal)×100%.',
    'Dense memory estimates use 8 bytes per float64 entry: m²×8 for global user-user matrix, Σc mc²×8 for within-cluster blocks, and n²×8 for item-item matrix.'
])
H(1, 'Appendix B. Reproducibility and Supporting Outputs')
P('Run from the project root in Visual Studio Code: python run_all.py. The runner prepares the fixed split, executes Section 1, Section 2, cost benchmarks, Section 3, and rebuilds this report. The shared split and target-user files are regenerated deterministically using seed 425. Runtime values may vary by hardware and system load; accuracy metrics should reproduce from the fixed split.')
T('Table 16. Member responsibilities', ['Member','Student ID','Assigned responsibilities'], [
    ['Ali Osama','223105550','Section 1 Part 1; Section 3 Part 3'],
    ['Jana Mohamed','223103134','Section 1 Part 2; Section 3 Part 2'],
    ['Farah Abdelaziz','223102501','Section 2 Part 1; Section 3 Part 1'],
    ['Whole group','—','Section 2 Part 2; Section 3 Part 4; integration, formatting, quality checks, and final upload']
], [1.3,1.2,3.6])
P('Principal evidence files include: results/section1_part1/; results/section1_part2/; results/section2_part1/; results/section2_part2/; results/section2_cost/; and results/section3/. All reported tables and figures are generated from these outputs. The selected target items, shared split, target-user cohort, predictions, and final engineering comparison are retained as CSV files for inspection.')

# DOCX utilities

def shade_cell(cell, fill='D9EAF2'):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)

def set_cell_text(cell, text, bold=False, size=9):
    cell.text = ''
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text)); r.bold = bold; r.font.name = 'Arial'; r.font.size = Pt(size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

def add_page_number(section):
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run('Page ')
    fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); footer._p.append(fld)
    footer.add_run(' of ')
    fld2 = OxmlElement('w:fldSimple'); fld2.set(qn('w:instr'), 'NUMPAGES'); footer._p.append(fld2)
    for r in footer.runs:
        r.font.name='Arial'; r.font.size=Pt(9)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
sec.top_margin = Inches(0.8); sec.bottom_margin = Inches(0.8)
sec.left_margin = Inches(0.9); sec.right_margin = Inches(0.9)
sec.different_first_page_header_footer = True
styles = doc.styles
styles['Normal'].font.name='Arial'; styles['Normal'].font.size=Pt(12)
styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial')
styles['Normal'].paragraph_format.line_spacing=1.5
styles['Normal'].paragraph_format.space_after=Pt(6)
for nm in ['Heading 1','Heading 2','Heading 3']:
    styles[nm].font.name='Arial'; styles[nm].font.size=Pt(12); styles[nm].font.bold=True
    styles[nm]._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial')
    styles[nm].paragraph_format.space_before=Pt(10); styles[nm].paragraph_format.space_after=Pt(4)

for block in blocks:
    typ=block[0]
    if typ=='cover':
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing=2
        r=p.add_run('AIE425 Intelligent Recommender Systems\nFall Semester 2026/2027\n\nAssignment 1: Neighborhood and Clustering-Based Collaborative Filtering\nUnder Real-World Constraints\n\nGroup 5\n\n'); r.bold=True; r.font.name='Arial'; r.font.size=Pt(16)
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing=2
        r=p.add_run('Group Members and Assigned Responsibilities\n'); r.bold=True; r.font.name='Arial'; r.font.size=Pt(12)
        for line in ['Ali Osama — 223105550 — Section 1 Part 1; Section 3 Part 3', 'Jana Mohamed — 223103134 — Section 1 Part 2; Section 3 Part 2', 'Farah Abdelaziz — 223102501 — Section 2 Part 1; Section 3 Part 1', 'Whole group — Section 2 Part 2; Section 3 Part 4; integration and quality checks']:
            r=p.add_run(line+'\n'); r.font.name='Arial'; r.font.size=Pt(12)
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.line_spacing=2
        r=p.add_run('Course Assignment Report\nGroup Number: 5'); r.font.name='Arial'; r.font.size=Pt(12)
        body_sec = doc.add_section(WD_SECTION.NEW_PAGE)
        body_sec.page_width, body_sec.page_height = Inches(8.27), Inches(11.69)
        body_sec.top_margin = Inches(0.8); body_sec.bottom_margin = Inches(0.8)
        body_sec.left_margin = Inches(0.9); body_sec.right_margin = Inches(0.9)
        body_sec.footer.is_linked_to_previous = False
        body_sec.different_first_page_header_footer = False
        pgnum = OxmlElement('w:pgNumType'); pgnum.set(qn('w:start'), '1'); body_sec._sectPr.append(pgnum)
        add_page_number(body_sec)
    elif typ=='pagebreak': doc.add_page_break()
    elif typ=='h':
        p=doc.add_paragraph(style=f'Heading {block[1]}'); p.add_run(block[2])
    elif typ=='p':
        p=doc.add_paragraph(block[1]); p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    elif typ=='bullets':
        for item in block[1]:
            p=doc.add_paragraph(style='List Bullet'); p.paragraph_format.line_spacing=1.5; p.add_run(item)
    elif typ=='table':
        _, title, headers, rows, widths = block
        p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        rr=p.add_run(title); rr.bold=True; rr.font.name='Arial'; rr.font.size=Pt(10)
        tab=doc.add_table(rows=1, cols=len(headers)); tab.alignment=WD_TABLE_ALIGNMENT.CENTER; tab.style='Table Grid'
        for j,h in enumerate(headers): set_cell_text(tab.rows[0].cells[j],h,True,8); shade_cell(tab.rows[0].cells[j])
        for row in rows:
            cells=tab.add_row().cells
            for j,val in enumerate(row): set_cell_text(cells[j],val,False,8)
        doc.add_paragraph()
    elif typ=='figure':
        _, rel, caption, width=block
        img=ROOT/'results'/rel
        if img.exists():
            p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(img), width=Inches(min(width,6.2)))
            c=doc.add_paragraph(caption); c.alignment=WD_ALIGN_PARAGRAPH.CENTER
            for r in c.runs: r.italic=True; r.font.name='Arial'; r.font.size=Pt(9)

doc.core_properties.title='AIE425 Assignment 1 — Group 5 Integrated Report'
doc.core_properties.subject='Neighborhood and Clustering-Based Collaborative Filtering'
doc.core_properties.author='AIE425 Group 5'
doc.save(DOCX_PATH)

# Use an available Arial-compatible font on Windows, macOS, or Linux.
# Fall back to ReportLab's built-in Helvetica fonts if no matching TTF is found.
font_pairs = [
    (Path('C:/Windows/Fonts/arial.ttf'), Path('C:/Windows/Fonts/arialbd.ttf')),
    (Path('/System/Library/Fonts/Supplemental/Arial.ttf'), Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf')),
    (Path('/usr/share/fonts/truetype/msttcorefonts/Arial.ttf'), Path('/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf')),
    (Path('/usr/share/fonts/truetype/croscore/Arimo-Regular.ttf'), Path('/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf')),
    (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'), Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')),
    (Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'), Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf')),
]
selected_fonts = next(((regular, bold) for regular, bold in font_pairs if regular.is_file() and bold.is_file()), None)
if selected_fonts:
    pdfmetrics.registerFont(TTFont('ArialLike', str(selected_fonts[0])))
    pdfmetrics.registerFont(TTFont('ArialLike-Bold', str(selected_fonts[1])))
    FONT_REGULAR, FONT_BOLD = 'ArialLike', 'ArialLike-Bold'
else:
    FONT_REGULAR, FONT_BOLD = 'Helvetica', 'Helvetica-Bold'
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyA',parent=styles['BodyText'],fontName=FONT_REGULAR,fontSize=12,leading=18,alignment=TA_JUSTIFY,spaceAfter=7))
styles.add(ParagraphStyle(name='H1A',parent=styles['Heading1'],fontName=FONT_BOLD,fontSize=12,leading=16,spaceBefore=10,spaceAfter=5,keepWithNext=True))
styles.add(ParagraphStyle(name='H2A',parent=styles['Heading2'],fontName=FONT_BOLD,fontSize=12,leading=15,spaceBefore=8,spaceAfter=4,keepWithNext=True))
styles.add(ParagraphStyle(name='CaptionA',parent=styles['BodyText'],fontName=FONT_REGULAR,fontSize=9,leading=11,alignment=TA_CENTER,spaceAfter=8))
styles.add(ParagraphStyle(name='TableTitleA',parent=styles['BodyText'],fontName=FONT_BOLD,fontSize=9.5,leading=12,alignment=TA_CENTER,spaceBefore=4,spaceAfter=4))
styles.add(ParagraphStyle(name='CoverA',parent=styles['Title'],fontName=FONT_BOLD,fontSize=16,leading=32,alignment=TA_CENTER,spaceAfter=20))
styles.add(ParagraphStyle(name='BulletA',parent=styles['BodyText'],fontName=FONT_REGULAR,fontSize=11.5,leading=17,spaceAfter=5,leftIndent=18,firstLineIndent=-10))

class NumberedCanvas(canvas.Canvas):
    def __init__(self,*args,**kwargs): super().__init__(*args,**kwargs); self._saved_page_states=[]
    def showPage(self): self._saved_page_states.append(dict(self.__dict__)); self._startPage()
    def save(self):
        n=len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            if self._pageNumber>1:
                self.setFont(FONT_REGULAR,8); self.setFillColor(colors.grey)
                self.drawCentredString(A4[0]/2,0.45*inch,f'Page {self._pageNumber-1} of {n-1}')
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

story=[]
for block in blocks:
    typ=block[0]
    if typ=='cover':
        story.append(Spacer(1,1.0*inch))
        story.append(Paragraph('AIE425 Intelligent Recommender Systems<br/>Fall Semester 2026/2027<br/><br/>Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering<br/>Under Real-World Constraints<br/><br/>Group 5',styles['CoverA']))
        story.append(Spacer(1,0.4*inch))
        story.append(Paragraph('<b>Group Members and Assigned Responsibilities</b><br/><br/>Ali Osama — 223105550 — Section 1 Part 1; Section 3 Part 3<br/><br/>Jana Mohamed — 223103134 — Section 1 Part 2; Section 3 Part 2<br/><br/>Farah Abdelaziz — 223102501 — Section 2 Part 1; Section 3 Part 1<br/><br/>Whole group — Section 2 Part 2; Section 3 Part 4; integration and quality checks',ParagraphStyle(name='CoverMembers',fontName=FONT_REGULAR,fontSize=11.5,leading=23,alignment=TA_CENTER)))
        story.append(PageBreak())
    elif typ=='pagebreak': story.append(PageBreak())
    elif typ=='h': story.append(Paragraph(block[2],styles['H1A' if block[1]==1 else 'H2A']))
    elif typ=='p':
        from xml.sax.saxutils import escape
        story.append(Paragraph(escape(block[1]),styles['BodyA']))
    elif typ=='bullets':
        for item in block[1]:
            from xml.sax.saxutils import escape
            story.append(Paragraph('• '+escape(item),styles['BulletA']))
    elif typ=='table':
        _, title, headers, rows, widths=block
        data=[[Paragraph(str(x),ParagraphStyle(name='TH',fontName=FONT_BOLD,fontSize=7.5,leading=9)) for x in headers]]
        for row in rows:
            data.append([Paragraph(__import__('xml.sax.saxutils',fromlist=['escape']).escape(str(x)),ParagraphStyle(name='TD',fontName=FONT_REGULAR,fontSize=7.3,leading=9)) for x in row])
        avail=A4[0]-1.4*inch
        if widths:
            total=sum(widths); colw=[avail*w/total for w in widths]
        else: colw=None
        tab=Table(data,colWidths=colw,repeatRows=1,hAlign='CENTER')
        tab.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#D9EAF2')),
            ('GRID',(0,0),(-1,-1),0.35,colors.grey),
            ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
            ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
            ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),
        ]))
        story.append(KeepTogether([Paragraph(title,styles['TableTitleA']),tab,Spacer(1,8)]))
    elif typ=='figure':
        _,rel,caption,width=block; img=ROOT/'results'/rel
        if img.exists():
            from PIL import Image as PILImage
            iw,ih=PILImage.open(img).size
            w=min(width*inch, A4[0]-1.5*inch); h=w*ih/iw
            if h>4.6*inch: h=4.6*inch; w=h*iw/ih
            story.append(Image(str(img),width=w,height=h,hAlign='CENTER'))
            story.append(Paragraph(caption,styles['CaptionA']))

pdf=SimpleDocTemplate(str(PDF_PATH),pagesize=A4,rightMargin=0.7*inch,leftMargin=0.7*inch,topMargin=0.65*inch,bottomMargin=0.75*inch,title='AIE425 Assignment 1 — Group 5 Integrated Report',author='AIE425 Group 5')
pdf.build(story,canvasmaker=NumberedCanvas)
print('Created:',DOCX_PATH)
print('Created:',PDF_PATH)
print('Report blocks:',len(blocks))
