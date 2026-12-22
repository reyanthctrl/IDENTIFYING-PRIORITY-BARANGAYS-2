import io
import os
import re
import unicodedata
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_predict, GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    roc_curve, auc,
)

# ============================================================================
# Page setup
# ============================================================================
st.set_page_config(page_title="Barangay Priority Dashboard", layout="wide")

st.markdown("""
<style>
.stTabs [data-baseweb="tab-list"] { gap: 8px; flex-wrap: wrap; }
.stTabs [data-baseweb="tab"] {
    border: 1px solid #cbd5e1; border-radius: 4px; padding: 8px 16px;
    background: #f8fafc; color: #1e293b; font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #1e40af !important; color: #ffffff !important; border-color: #1e40af !important;
