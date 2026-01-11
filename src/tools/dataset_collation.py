import pandas as pd
from tqdm import tqdm
import os

# """
# The directory dataset will be created with the following columns
# filepath | category | retinopathy grade | risk of macular edema | caption
# 
# filepath                  : The directory path referring to the image 
# category                  : Training/ Testing/ Valid
# retinopathy grade         : 0-5 referring to the severity of Retinopathy
#                             0 = No Retinopathy (Normal)
#                             1 = Mild Retinopathy
#                             2 = Moderate Retinopathy
#                             3 = Severe Retinopathy
#                             4 = Proliferative Retinopathy
#                             5 = Risk of macular edema
# risk of macular edema     : 1 / 0 referring to the risk of macular edema
#                             0 = No Risk
#                             1 = At Risk
# caption                   : The caption of the image
# """

rows = []

for category in tqdm(['train', 'test', 'valid'], desc="Processing categories"):
    category_path = os.path.join("data/img", category)

    for item in os.listdir(category_path):
        if item.lower().endswith(('.csv')):
            item_filepath = os.path.join(category_path, item)

            df = pd.read_csv(item_filepath)
            img_filepath_folder = os.path.join(category_path, "images")

            for row in tqdm(df.values, desc=f"Processing {category}", leave=False):
                img_filename, retinopathy_grade, risk, caption = row
                img_filepath = os.path.join(f"../../data/img/{category}/images/", img_filename)

                data = (img_filepath, category, int(retinopathy_grade), int(risk), caption)

                rows.append(data)

directory_dataframe = pd.DataFrame(rows)

directory_dataframe.columns = ['filepath', 'category', 'retinopathy_grade', 'risk_of_macular_edema', 'caption']

directory_dataframe.to_csv("data/csv/directory_dataset.csv", index=False)

train_df = directory_dataframe[directory_dataframe['category'] == 'train'].reset_index(drop=True)
val_df = directory_dataframe[directory_dataframe['category'] == 'valid'].reset_index(drop=True)
test_df = directory_dataframe[directory_dataframe['category'] == 'test'].reset_index(drop=True)

train_df.to_csv("data/csv/training.csv", index=False)
val_df.to_csv("data/csv/validation.csv", index=False)
test_df.to_csv("data/csv/testing.csv", index=False)

print(f"Splitting is done!")