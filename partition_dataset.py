import pandas as pd
from sklearn.model_selection import train_test_split

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv("measures_v2.csv")

print("\nOriginal Dataset Shape:")
print(df.shape)

# =====================================================
# SHUFFLE DATASET
# =====================================================

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# =====================================================
# SPLIT DATASET
#
# 75% PRETRAIN
# 10% CLIENT 1
# 10% CLIENT 2
# 5% EVALUATION
# =====================================================

# First split:
# 75% pretrain
# 25% remaining

pretrain_df, remaining_df = train_test_split(
    df,
    test_size=0.25,
    random_state=42
)

# Split remaining 25%
# 20% of remaining -> evaluation
# = 5% of total dataset

temp_df, eval_df = train_test_split(
    remaining_df,
    test_size=0.20,
    random_state=42
)

# Split remaining equally
# = 10% + 10%

client1_df, client2_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42
)

# =====================================================
# SAVE CSV FILES
# =====================================================

pretrain_df.to_csv("pretrain.csv", index=False)
client1_df.to_csv("client1.csv", index=False)
client2_df.to_csv("client2.csv", index=False)
eval_df.to_csv("eval.csv", index=False)

# =====================================================
# PRINT RESULTS
# =====================================================

print("\nDataset Partitions Created Successfully!\n")

print(f"Pretrain Dataset : {len(pretrain_df)} rows")
print(f"Client 1 Dataset : {len(client1_df)} rows")
print(f"Client 2 Dataset : {len(client2_df)} rows")
print(f"Evaluation Dataset : {len(eval_df)} rows")
