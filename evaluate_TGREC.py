import argparse
import os
import torch

from model import TGRec
from data import Data
from evaluation import eval_users

parser = argparse.ArgumentParser('Evaluate TGSRec on test set')
parser.add_argument('--model_path', type=str, required=True, help='Path to saved model checkpoint')
parser.add_argument('-d', '--data', type=str, default='wikipedia', help='Dataset name')
parser.add_argument('--bs', type=int, default=200, help='Batch size')
parser.add_argument('--n_degree', type=int, default=20, help='Number of neighbors to sample')
parser.add_argument('--n_head', type=int, default=2, help='Number of attention heads')
parser.add_argument('--n_layer', type=int, default=2, help='Number of network layers')
parser.add_argument('--drop_out', type=float, default=0.1, help='Dropout probability')
parser.add_argument('--lr', type=float, default=0.005, help='Learning rate')
parser.add_argument('--node_dim', type=int, default=20, help='Node embedding dimension')
parser.add_argument('--time_dim', type=int, default=20, help='Time embedding dimension')
parser.add_argument('--agg_method', type=str, choices=['attn', 'lstm', 'mean'], default='attn')
parser.add_argument('--attn_mode', type=str, choices=['prod', 'map'], default='prod')
parser.add_argument('--time', type=str, choices=['time', 'pos', 'empty', 'disentangle'], default='time')
parser.add_argument('--uniform', action='store_true', help='Uniform neighbor sampling')
parser.add_argument('--negsampleeval', type=int, default=-1, help='Number of negative samples for eval')
args = parser.parse_args()

BATCH_SIZE = args.bs
NUM_NEIGHBORS = args.n_degree
NUM_HEADS = args.n_head
DROP_OUT = args.drop_out
USE_TIME = args.time
AGG_METHOD = args.agg_method
ATTN_MODE = args.attn_mode
NUM_LAYER = args.n_layer
NODE_DIM = args.node_dim
TIME_DIM = args.time_dim
DATASET = args.data

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
data = Data(DATASET, args)
n_nodes = data.max_idx
print(f"n_nodes: {n_nodes}")
print(f"n_edges: {data.num_total_edges}")

# Build model
tgan = TGRec(
    data.train_ngh_finder, n_nodes+1, args,
    num_layers=NUM_LAYER, use_time=USE_TIME, agg_method=AGG_METHOD, attn_mode=ATTN_MODE,
    seq_len=NUM_NEIGHBORS, n_head=NUM_HEADS, drop_out=DROP_OUT, node_dim=NODE_DIM, time_dim=TIME_DIM
)
tgan = tgan.to(device)

# Load checkpoint
assert os.path.isfile(args.model_path), f"Model checkpoint not found: {args.model_path}"
checkpoint = torch.load(args.model_path, map_location=device)
tgan.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded model from {args.model_path}")

# Switch to full neighbor finder for evaluation
tgan.ngh_finder = data.full_ngh_finder

# Evaluate on test set
with torch.no_grad():
    tgan.eval()
    test_result, test_pred_output = eval_users(
        tgan,
        data.test_src_l, data.test_dst_l, data.test_ts_l,
        data.train_src_l, data.train_dst_l,
        args
    )
    print('Test results:', test_result)