# AIE425 Section 2 Part 1 | Farah Abdelaziz (223102501)
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results'/'section2_part1'
train=pd.read_csv(ROOT/'results'/'shared'/'train_ratings.csv')
sims=pd.read_csv(OUT/'all_user_similarities.csv')
changes=pd.read_csv(OUT/'neighbor_ranking_changes.csv')
means=train.groupby('UserID').Rating.mean().to_dict()
groups={int(u):g.set_index('MovieID').Rating.to_dict() for u,g in train.groupby('UserID')}
# Pick two target users with changed top-10 identities across measures and enough shared ratings.
chosen=[]
top10=pd.read_csv(OUT/'top10_neighbors_by_similarity.csv')
for target in changes.TargetUserID.drop_duplicates():
    pairs=top10[top10.TargetUserID==target].sort_values('Rank')
    candidate_ids=pairs.NeighborUserID.drop_duplicates().tolist()
    for n in candidate_ids:
        common=sorted(set(groups[int(target)])&set(groups[int(n)]))
        # Require the neighbor to appear in some, but not all, methods' top-10 lists.
        appearances=pairs[pairs.NeighborUserID==n].Method.nunique()
        if len(common)>=3 and appearances<3:
            chosen.append((int(target),int(n),common))
            break
    if len(chosen)>=2: break
rows=[]
for case,(u,v,common) in enumerate(chosen,1):
    sr=sims[(sims.TargetUserID==u)&(sims.NeighborUserID==v)].iloc[0]
    for rank_method in ['Raw Cosine','Mean-Centered Cosine','Pearson']:
        ranked=pd.read_csv(OUT/'top10_neighbors_by_similarity.csv')
        r=ranked[(ranked.TargetUserID==u)&(ranked.NeighborUserID==v)&(ranked.Method==rank_method)]
        rank=int(r.Rank.iloc[0]) if len(r) else 'Not in top 10'
        score=float(sr[rank_method]) if pd.notna(sr[rank_method]) else np.nan
        for item in common:
            ru=float(groups[u][item]); rv=float(groups[v][item])
            rows.append({'Case':case,'TargetUserID':u,'NeighborUserID':v,'CommonItems':len(common),'MovieID':item,
              'TargetRating':ru,'NeighborRating':rv,'TargetUserMean':means[u],'NeighborUserMean':means[v],
              'TargetCenteredRating':ru-means[u],'NeighborCenteredRating':rv-means[v],
              'TargetCommonSetMean':np.mean([groups[u][x] for x in common]),
              'NeighborCommonSetMean':np.mean([groups[v][x] for x in common]),
              'TargetPearsonDeviation':ru-np.mean([groups[u][x] for x in common]),
              'NeighborPearsonDeviation':rv-np.mean([groups[v][x] for x in common]),
              'SimilarityMethod':rank_method,'SimilarityScore':score,'NeighborRank':rank})
pd.DataFrame(rows).to_csv(OUT/'two_detailed_similarity_ranking_cases.csv',index=False)
# Correct the explanation so the written formula exactly matches the implemented significance weighting.
p=OUT/'discussion_questions.txt'
s=p.read_text(encoding='utf-8')
s=s.replace('Under the specified overlap discount s*n/(n+beta), a lower raw similarity with much larger overlap can exceed a higher raw similarity with very small overlap after discounting.', 'Under the implemented overlap discount s*min(n/beta, 1), a lower raw similarity with overlap at or above beta can exceed a higher raw similarity with very small overlap after discounting.')
s=s.replace('Discount formula: DS(u,v) = similarity(u,v) * min(common_items(u,v)/beta, 1).', 'Discount formula used consistently in code and results: DS(u,v) = similarity(u,v) * min(common_items(u,v)/beta, 1).')
p.write_text(s,encoding='utf-8')
print('Detailed cases created for:',chosen)
print('Rows:',len(rows))
