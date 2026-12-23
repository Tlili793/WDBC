from data.load_data import load_data
from data.preprocessing import preprocess_and_save
X , y = load_data()
rep = preprocess_and_save(X,y)
print(rep) 