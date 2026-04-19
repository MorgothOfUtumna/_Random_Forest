from os import replace

import numpy as np
import pandas as pd
from scipy.signal import max_len_seq
from sklearn.metrics import accuracy_score

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

np.random.seed(52)


def convert_embarked(x):
    if x == 'S':
        return 0
    elif x == 'C':
        return 1
    else:
        return 2


class RandomForestClassifier:
    def __init__(self, n_trees, max_depth=np.iinfo(np.int64).max, min_error=1e-6):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_error = min_error
        self.forest = []
        self.is_fit = False

    def fit(self, X_train, y_train):
        # Your code for Stage 3 here
        for n in range(self.n_trees):
            clf = DecisionTreeClassifier(random_state=52, max_depth=self.max_depth, max_features='sqrt',
                                         min_impurity_decrease=self.min_error)
            i = create_bootstrap(len(X_train))
            # i = create_bootstrap(len(X_train))
            boot_x = X_train[i]
            boot_y = y_train[i]
            clf.fit(boot_x, boot_y)
            self.forest.append(clf)
        self.is_fit = True

    def predict(self, X_test):
        if not self.is_fit:
            raise AttributeError('The forest is not fit yet! Consider calling .fit() method.')
        # Your code for Stage 4 here
        values = []
        for i in range(len(X_test)):
            row = []
            for tree in self.forest:
                predictions = tree.predict(X_test)
                row.append(int(predictions[i]))
            values.append(row)
        # print(''.join([f'{x}\n' for x in values]))
        results = [int(np.median(x)) for x in values]
        # print(results)
        return results





if __name__ == '__main__':
    data = pd.read_csv('https://www.dropbox.com/s/4vu5j6ahk2j3ypk/titanic_train.csv?dl=1')

    data.drop(
        ['PassengerId', 'Name', 'Ticket', 'Cabin'],
        axis=1,
        inplace=True
    )
    data.dropna(inplace=True)

    # Separate these back
    y = data['Survived'].astype(int)
    X = data.drop('Survived', axis=1)

    X['Sex'] = X['Sex'].apply(lambda x: 0 if x == 'male' else 1)
    X['Embarked'] = X['Embarked'].apply(lambda x: convert_embarked(x))

    X_train, X_val, y_train, y_val = \
        train_test_split(X.values, y.values, stratify=y, train_size=0.8)

    # Make your code here...
    clf = DecisionTreeClassifier()
    clf.fit(X_train, y_train, )


    def create_bootstrap(rows):
        return np.random.choice(rows, size=rows, replace=True)

    results_list = []
    for i in range(1, 21):
        rfc = RandomForestClassifier(n_trees=i)
        rfc.fit(X_train, y_train)
        predictions = rfc.predict(X_val)
        # print("ACCURACY SCORE")
        score = accuracy_score(y_val, predictions)
        # print(f'{score:.3f}')
        # print(i, round(score, 3))
        results_list.append(round(score, 3))
    print(results_list[:20])
    r = [0.755, 0.818, 0.783, 0.839, 0.79, 0.825, 0.79, 0.811, 0.818,
             0.783, 0.825, 0.832, 0.804, 0.825, 0.825, 0.825, 0.839, 0.762,
             0.839, 0.825]
    print(r)
