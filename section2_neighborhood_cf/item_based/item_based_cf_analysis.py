# AIE425 Assignment Group 5 | Ali Osama (223105550), Jana Mohamed (223103134), Farah Abdelaziz (223102501)
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / 'results' / 'shared'
OUT = ROOT / 'results' / 'section2_part2'
OUT.mkdir(parents=True, exist_ok=True)
BETAS = [5, 10, 20, 40]
TOP_K = 10


def load():
    return (pd.read_csv(SHARED/'train_ratings.csv'), pd.read_csv(SHARED/'validation_ratings.csv'),
            pd.read_csv(SHARED/'test_ratings.csv'), pd.read_csv(SHARED/'target_users.csv'))


def build_matrices(train):
    users = np.sort(train.UserID.unique()).astype(int)
    items = np.sort(train.MovieID.unique()).astype(int)
    ur = {u:i for i,u in enumerate(users)}; ir = {m:i for i,m in enumerate(items)}
    means = train.groupby('UserID').Rating.mean().to_dict()
    r = train.UserID.map(ur).to_numpy(); c = train.MovieID.map(ir).to_numpy()
    vals = train.Rating.to_numpy(float)
    R = csr_matrix((vals,(r,c)), shape=(len(users),len(items)))
    P = R.copy(); P.data[:] = 1.0
    C = R.copy().tocoo()
    C.data = C.data - np.array([means[int(users[x])] for x in C.row])
    C = C.tocsr()
    C2 = C.copy(); C2.data **= 2
    return users, items, ur, ir, means, R, P, C, C2


def select_target_items(train, validation, test, items, target_ids):
    """Select 10 popular and 10 eligible infrequent items without test leakage.

    The popular group is the ten items with the highest training-rating counts.
    The infrequent group is selected from non-popular items with at least five
    training ratings and at least one validation interaction among the 30
    preselected target users. Infrequent items are ranked by training count
    only. Test-set counts are added to the output only after the 20 items have
    been selected; test observations never determine cohort membership.
    """
    counts = train.groupby('MovieID').size().reindex(items, fill_value=0)
    target_validation = validation[validation.UserID.isin(target_ids)]
    val_counts = target_validation.groupby('MovieID').size().reindex(items, fill_value=0)
    popular = counts.sort_values(ascending=False, kind='stable').head(10).index.tolist()

    support = pd.DataFrame({
        'MovieID': items,
        'TrainingRatings': [int(counts[m]) for m in items],
        'ValidationRatings': [int(val_counts[m]) for m in items],
    })
    rare_pool = support[
        (support.TrainingRatings >= 5) &
        (support.ValidationRatings > 0) &
        (~support.MovieID.isin(popular))
    ].sort_values(['TrainingRatings', 'MovieID'], ascending=[True, True], kind='stable')
    if len(rare_pool) < 10:
        raise ValueError('Fewer than ten infrequently rated items have the required training and validation support.')
    rare = rare_pool.head(10).MovieID.astype(int).tolist()
    selected = list(dict.fromkeys(popular + rare))

    # Test support is descriptive only and is calculated after cohort selection.
    target_test = test[test.UserID.isin(target_ids)]
    test_counts = target_test.groupby('MovieID').size().reindex(items, fill_value=0)
    support['TestRatings'] = [int(test_counts[m]) for m in items]
    out = support[support.MovieID.isin(selected)].copy()
    out['PopularityGroup'] = out.MovieID.map(
        {m: 'Popular' for m in popular} | {m: 'Infrequent' for m in rare}
    )
    out.to_csv(OUT/'selected_20_target_items.csv', index=False)
    return selected, counts


def calculate_item_similarities(selected, items, ir, P, C, C2):
    records=[]; top_by_item={}
    for movie in selected:
        j=ir[movie]
        common=(P[:,j].T @ P).toarray().ravel()
        dot=(C[:,j].T @ C).toarray().ravel()
        norm_i=(C2[:,j].T @ P).toarray().ravel()
        norm_j=(P[:,j].T @ C2).toarray().ravel()
        den=np.sqrt(np.maximum(norm_i,0)*np.maximum(norm_j,0))
        sim=np.divide(dot,den,out=np.full_like(dot,np.nan),where=(common>0)&(den>1e-12))
        frame=pd.DataFrame({'TargetItemID':movie,'CandidateItemID':items,'CommonRaters':common.astype(int),'AdjustedCosine':sim})
        frame=frame[frame.CandidateItemID != movie]
        records.extend(frame.to_dict('records'))
        top=frame.dropna().query('AdjustedCosine > 0').sort_values(['AdjustedCosine','CommonRaters','CandidateItemID'],ascending=[False,False,True]).head(TOP_K)
        top_by_item[movie]=top[['CandidateItemID','CommonRaters','AdjustedCosine']].to_dict('records')
    all_sims=pd.DataFrame(records)
    all_sims.to_csv(OUT/'all_target_item_similarities.csv',index=False)
    top_rows=[]
    for m, rows in top_by_item.items():
        for rank,row in enumerate(rows,1): top_rows.append({'TargetItemID':m,'Rank':rank,**row})
    pd.DataFrame(top_rows).to_csv(OUT/'top10_similar_items_before_discount.csv',index=False)
    return all_sims


def top_neighbors(all_sims,beta=None):
    d=all_sims.copy()
    if beta is not None:
        d['DiscountedSimilarity']=d.AdjustedCosine*np.minimum(d.CommonRaters/beta,1.0)
    else: d['DiscountedSimilarity']=d.AdjustedCosine
    d=d.dropna(subset=['DiscountedSimilarity'])
    d=d[d.DiscountedSimilarity>0]
    d=d.sort_values(['TargetItemID','DiscountedSimilarity','CommonRaters','CandidateItemID'],ascending=[True,False,False,True])
    d['Rank']=d.groupby('TargetItemID').cumcount()+1
    return d.groupby('TargetItemID').head(TOP_K).copy()


def predict_item(user,movie,neighbors,rating_lookup,means):
    rated=[]
    for row in neighbors:
        candidate=int(row.CandidateItemID); s=float(row.DiscountedSimilarity)
        rating=rating_lookup.get(user,{}).get(candidate)
        if rating is not None: rated.append((s,rating))
    if not rated: return np.nan,0
    num=sum(s*(r-means[user]) for s,r in rated); den=sum(abs(s) for s,_ in rated)
    if den<=0:return np.nan,len(rated)
    return float(np.clip(means[user]+num/den,1,5)),len(rated)


def evaluate(split, selected, top, rating_lookup, means, split_name, beta, target_ids=None):
    requested=split[split.MovieID.isin(selected)].copy()
    if target_ids is not None:
        requested=requested[requested.UserID.isin(target_ids)].copy()
    groups={int(m):g for m,g in top.groupby('TargetItemID')}
    rows=[]
    for x in requested.itertuples(index=False):
        pred,n=predict_item(int(x.UserID),int(x.MovieID),groups.get(int(x.MovieID),pd.DataFrame()).itertuples(index=False),rating_lookup,means)
        rows.append({'UserID':int(x.UserID),'MovieID':int(x.MovieID),'ActualRating':float(x.Rating),'PredictedRating':pred,'NeighborsUsed':n,'Split':split_name,'Beta':beta})
    columns=['UserID','MovieID','ActualRating','PredictedRating','NeighborsUsed','Split','Beta']
    d=pd.DataFrame(rows, columns=columns)
    valid=d.dropna(subset=['PredictedRating'])
    err=valid.ActualRating-valid.PredictedRating
    metrics={'Split':split_name,'Beta':beta,'Requested':len(d),'Predicted':len(valid),'MAE':float(np.mean(abs(err))) if len(err) else np.nan,'RMSE':float(np.sqrt(np.mean(err**2))) if len(err) else np.nan,'CoveragePercent':100*len(valid)/len(d) if len(d) else 0}
    return metrics,d


def main():
    train,val,test,targets=load()
    users,items,ur,ir,means,R,P,C,C2=build_matrices(train)
    target_ids=set(targets.UserID.astype(int))
    # Target-item selection uses training popularity and validation support only.
    # Test rows are reserved for final evaluation and do not affect item selection.
    selected,counts=select_target_items(train,val,test,items,target_ids)
    sims=calculate_item_similarities(selected,items,ir,P,C,C2)
    rating_lookup={int(u):dict(zip(g.MovieID.astype(int),g.Rating.astype(float))) for u,g in train.groupby('UserID')}
    # Discounted top-10 lists, validation chooses beta.
    val_metrics=[]; test_metrics=[]; test_preds=[]; val_preds=[]; neighbor_change=[]
    base=top_neighbors(sims,None)
    for beta in BETAS:
        top=top_neighbors(sims,beta)
        before={int(m):set(g.CandidateItemID.astype(int)) for m,g in base.groupby('TargetItemID')}
        after={int(m):set(g.CandidateItemID.astype(int)) for m,g in top.groupby('TargetItemID')}
        for m in selected:
            neighbor_change.append({'TargetItemID':m,'Beta':beta,'ReplacedFromTop10':TOP_K-len(before.get(m,set())&after.get(m,set()))})
        mv,pv=evaluate(val,selected,top,rating_lookup,means,'Validation',beta,target_ids); val_metrics.append(mv); val_preds.append(pv)
        mt,pt=evaluate(test,selected,top,rating_lookup,means,'Test',beta,target_ids); test_metrics.append(mt); test_preds.append(pt)
    vdf=pd.DataFrame(val_metrics); vdf.to_csv(OUT/'item_based_validation_metrics_by_beta.csv',index=False)
    tdf=pd.DataFrame(test_metrics); tdf.to_csv(OUT/'item_based_test_metrics_by_beta.csv',index=False)
    pd.DataFrame(neighbor_change).to_csv(OUT/'item_neighbor_replacements_by_beta.csv',index=False)
    # Reliability-first selection: prioritize validation coverage, then lower MAE/RMSE.
    best=vdf.sort_values(['CoveragePercent','MAE','RMSE'],ascending=[False,True,True]).iloc[0]
    beta=int(best.Beta); besttop=top_neighbors(sims,beta)
    besttop.to_csv(OUT/'top10_similar_items_after_discount.csv',index=False)
    bestm,bestpred=evaluate(test,selected,besttop,rating_lookup,means,'Test',beta,target_ids)
    bestpred.to_csv(OUT/'item_based_test_predictions.csv',index=False)
    pd.DataFrame([bestm]).to_csv(OUT/'item_based_best_test_metrics.csv',index=False)
    # Popularity split analysis on test predictions
    pop_map=dict(zip(pd.read_csv(OUT/'selected_20_target_items.csv').MovieID,pd.read_csv(OUT/'selected_20_target_items.csv').PopularityGroup))
    bestpred['PopularityGroup']=bestpred.MovieID.map(pop_map)
    pop=[]
    for group,g in bestpred.groupby('PopularityGroup'):
        valid=g.dropna(subset=['PredictedRating']); e=valid.ActualRating-valid.PredictedRating
        pop.append({'PopularityGroup':group,'Requested':len(g),'Predicted':len(valid),'MAE':float(np.mean(abs(e))) if len(e) else np.nan,'RMSE':float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,'CoveragePercent':100*len(valid)/len(g) if len(g) else 0})
    pd.DataFrame(pop).to_csv(OUT/'popular_vs_infrequent_item_metrics.csv',index=False)
    # Compare the effect of significance weighting on popular
    # and infrequent items, including the no-discount baseline.

    popularity_discount_results = []

    selected_df = pd.read_csv(OUT / 'selected_20_target_items.csv')

    for discount_beta in [None, 5, 10, 20, 40]:

        if discount_beta is None:
            discount_label = 'No Discount'
        else:
            discount_label = f'Beta={discount_beta}'

        discounted_top = top_neighbors(sims, discount_beta)

        for group in ['Popular', 'Infrequent']:

            group_items = selected_df.loc[
                selected_df['PopularityGroup'] == group,
                'MovieID'
            ].astype(int).tolist()

            group_test = test[test.MovieID.isin(group_items) & test.UserID.isin(target_ids)].copy()

            group_metrics, group_predictions = evaluate(
                group_test,
                group_items,
                discounted_top,
                rating_lookup,
                means,
                'Test',
                discount_beta,
                target_ids
            )

            popularity_discount_results.append({
                'PopularityGroup': group,
                'DiscountSetting': discount_label,
                'Beta': discount_beta,
                'Requested': group_metrics['Requested'],
                'Predicted': group_metrics['Predicted'],
                'MAE': group_metrics['MAE'],
                'RMSE': group_metrics['RMSE'],
                'CoveragePercent': group_metrics['CoveragePercent']
            })

    popularity_discount_df = pd.DataFrame(
        popularity_discount_results
    )

    popularity_discount_df.to_csv(
        OUT / 'popularity_discount_effect_comparison.csv',
        index=False
    )

    print('\nPOPULARITY GROUP DISCOUNT COMPARISON:')
    print(popularity_discount_df.to_string(index=False))
    # Compare with the validation-selected best user-based configuration
    # on identical requested test pairs.

    sys.path.insert(0, str(ROOT / 'section2_neighborhood_cf' / 'user_based'))
    import user_based_cf_analysis as ub

    _, _, _, _ = ub.load_data()

    ui, uratings, umeans = ub.build_user_data(train)

    sim_path = ROOT / 'results' / 'section2_part1' / 'all_user_similarities.csv'
    usims = pd.read_csv(sim_path)

    # A. Common test pairs: same users AND same selected target items.
    subset = test[
        test.MovieID.isin(selected) &
        test.UserID.isin(target_ids)
    ].copy()

    # Select the best user-based configuration from validation outputs rather
    # than hard-coding a method or hyperparameter.
    best_user_candidates = pd.read_csv(
        ROOT / 'results' / 'section2_part1' / 'best_neighborhood_size_by_validation.csv'
    )
    best_user = best_user_candidates.sort_values(
        ['CoveragePercent', 'MAE', 'RMSE'], ascending=[False, True, True]
    ).iloc[0]
    user_method = str(best_user['Method'])
    user_beta = int(best_user['Beta'])
    user_k = int(best_user['K'])

    um, up = ub.evaluate(
        subset, usims, ui, uratings, umeans,
        user_method,
        beta=user_beta, k=user_k,
        split_name='TestSelectedItems'
    )

    # Item-based comparison on the exact same requested pairs as the user-based
    # method (the 30 designated target users). The separate all-user item scope
    # remains in item_based_test_predictions.csv.
    bestm_target, bestpred_target = evaluate(
        subset, selected, besttop, rating_lookup, means,
        'TestSelectedItems', beta, target_ids
    )
    up.to_csv(OUT / 'user_based_predictions_same_test_pairs.csv', index=False)
    bestpred_target.to_csv(OUT / 'item_based_predictions_same_test_pairs.csv', index=False)

    # Verify that both methods evaluated exactly the same requested test pairs.
    user_pairs = set(zip(up.UserID, up.MovieID))
    item_pairs = set(zip(bestpred_target.UserID, bestpred_target.MovieID))
    if user_pairs != item_pairs:
        raise ValueError(
            'ERROR: User-Based and Item-Based predictions do not '
            'contain exactly the same requested test pairs.'
        )

    # Save the fair, common-test-pairs comparison.
    comparison = pd.DataFrame([
        {
            'Method': f'User-Based {user_method}',
            'Beta': user_beta,
            'K': user_k,
            **{
                k: um[k] for k in
                ['Requested', 'Predicted', 'MAE', 'RMSE', 'CoveragePercent']
            }
        },
        {
            'Method': 'Item-Based Adjusted Cosine',
            'Beta': beta,
            'K': 10,
            **{
                k: bestm_target[k] for k in
                ['Requested', 'Predicted', 'MAE', 'RMSE', 'CoveragePercent']
            }
        }
    ])

    comparison.to_csv(
        OUT / 'user_vs_item_same_test_pairs.csv',
        index=False
    )

    # Accuracy on the intersection where BOTH methods returned a prediction.
    # This isolates prediction quality from the coverage difference on the
    # common 39 requested pairs; coverage on the full requested set remains
    # reported separately above.
    both_predicted = up.merge(
        bestpred_target,
        on=['UserID', 'MovieID', 'ActualRating'],
        suffixes=('_User', '_Item')
    ).dropna(subset=['PredictedRating_User', 'PredictedRating_Item'])
    both_rows = []
    for label, column in [
        ('User-Based ' + user_method, 'PredictedRating_User'),
        ('Item-Based Adjusted Cosine', 'PredictedRating_Item'),
    ]:
        errors = both_predicted['ActualRating'] - both_predicted[column]
        both_rows.append({
            'Method': label,
            'CommonSuccessfullyPredictedPairs': len(both_predicted),
            'MAE': float(np.mean(np.abs(errors))) if len(errors) else np.nan,
            'RMSE': float(np.sqrt(np.mean(errors ** 2))) if len(errors) else np.nan,
        })
    pd.DataFrame(both_rows).to_csv(
        OUT / 'user_vs_item_common_successful_metrics.csv', index=False
    )
    both_predicted.to_csv(
        OUT / 'user_vs_item_common_successful_predictions.csv', index=False
    )

    # B. Overall coverage: evaluate each method on its own full eligible scope.
    full_user_test = test[
        test.UserID.isin(target_ids)
    ].copy()

    user_overall_metrics, user_overall_predictions = ub.evaluate(
        full_user_test,
        usims,
        ui,
        uratings,
        umeans,
        user_method,
        beta=user_beta,
        k=user_k,
        split_name='OverallTest'
    )

    user_overall_predictions.to_csv(
        OUT / 'user_based_overall_test_predictions.csv',
        index=False
    )

    overall_coverage = pd.DataFrame([
        {
            'Method': f'User-Based {user_method}',
            'Beta': user_beta,
            'K': user_k,
            'EligibleTestRequests': user_overall_metrics['Requested'],
            'SuccessfulPredictions': user_overall_metrics['Predicted'],
            'CoveragePercent': user_overall_metrics['CoveragePercent'],
            'EvaluationScope':
                'All eligible test ratings for 30 target users'
        },
        {
            'Method': 'Item-Based Adjusted Cosine',
            'Beta': beta,
            'K': 10,
            'EligibleTestRequests': bestm['Requested'],
            'SuccessfulPredictions': bestm['Predicted'],
            'CoveragePercent': bestm['CoveragePercent'],
            'EvaluationScope':
                'Test ratings for the 20 selected items among the 30 target users'
        }
    ])

    overall_coverage.to_csv(
        OUT / 'overall_coverage_comparison.csv',
        index=False
    )

    print('\nCOMMON TEST PAIRS COMPARISON:')
    print(comparison.to_string(index=False))

    print('\nOVERALL COVERAGE COMPARISON:')
    print(overall_coverage.to_string(index=False))

    print('\nVerified common requested pairs:', len(user_pairs))
    # Largest prediction disagreements where both methods predicted.
    joined=up.merge(bestpred_target,on=['UserID','MovieID','ActualRating'],suffixes=('_User','_Item'))
    joined=joined.dropna(subset=['PredictedRating_User','PredictedRating_Item'])
    joined['AbsolutePredictionDifference']=abs(joined.PredictedRating_User-joined.PredictedRating_Item)
    joined.sort_values('AbsolutePredictionDifference',ascending=False).head(30).to_csv(OUT/'largest_user_item_prediction_differences.csv',index=False)
    print('SECTION 2 PART 2 FINISHED')
    print('Selected target items:',len(selected),'(10 popular + 10 infrequent)')
    print('Validation metrics by beta:\n',vdf.to_string(index=False))
    print('Best item-based beta:',beta)
    print('Validation-selected user-based configuration:', user_method, 'beta=', user_beta, 'K=', user_k)
    print('Best item-based test metrics (all users, selected items):',bestm)
    print('Best item-based common-scope test metrics (30 targets):',bestm_target)
    print('User vs item same test observations:\n',comparison.to_string(index=False))
    print('Output:',OUT)

if __name__=='__main__': main()
