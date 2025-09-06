import pandas as pd
import numpy as np

from graph import NeighborFinder
from utils import RandEdgeSampler

class Data():

    def __init__(self, DATASET, args):
        ### Load data and train val test split
        g_df = pd.read_csv('./processed/ml_{}.csv'.format(DATASET)) # processed data按照时间戳排序
        self.split_data(g_df, args)


    def split_data(self, g_df, args):
        
        val_time, test_time = list(np.quantile(g_df.ts, [0.80, 0.90]))  # 获取分割时间点
        
        src_l = g_df.u.values
        dst_l = g_df.i.values
        e_idx_l = g_df.idx.values
        label_l = g_df.label.values
        ts_l = g_df.ts.values
        
        self.max_idx = max(src_l.max(), dst_l.max())    # 获取最大节点索引（其实就是dst_l的最大值）,src_l.max()=943, dst_l.max()=2625
        self.num_total_edges = len(src_l)   # 获取总边数

        # total_node_set = set(np.unique(np.hstack([g_df.u.values, g_df.i.values])))  # 获取所有节点的集合
        # num_total_unique_nodes = len(total_node_set) # 获取所有节点的数量
        
        valid_train_flag = (ts_l <= val_time)
        
        self.train_src_l = src_l[valid_train_flag]  # 训练集的源节点、目标节点、时间戳、边索引和标签
        self.train_dst_l = dst_l[valid_train_flag]
        self.train_ts_l = ts_l[valid_train_flag]
        self.train_e_idx_l = e_idx_l[valid_train_flag]
        self.train_label_l = label_l[valid_train_flag]
        self.valid_train_userset = set(np.unique(self.train_src_l)) # 源节点与目标节点的集合
        self.valid_train_itemset = set(np.unique(self.train_dst_l))
        
        # select validation and test dataset
        valid_val_flag = (ts_l <= test_time) * (ts_l > val_time)
        valid_test_flag = ts_l > test_time
        
        # validation and test with all edges
        val_src_l = src_l[valid_val_flag]
        val_dst_l = dst_l[valid_val_flag]
        val_ts_l = ts_l[valid_val_flag]
        val_e_idx_l = e_idx_l[valid_val_flag]
        val_label_l = label_l[valid_val_flag]
        # 只保留源节点和目标节点在训练集中的边，原始valid中有9997个样本，经排除后剩1516个样本
        valid_is_old_node_edge = np.array([(a in self.valid_train_userset and b in self.valid_train_itemset) for a, b in zip(val_src_l, val_dst_l)])
        self.val_src_l = val_src_l[valid_is_old_node_edge]
        self.val_dst_l = val_dst_l[valid_is_old_node_edge]
        self.val_ts_l = val_ts_l[valid_is_old_node_edge]
        self.val_e_idx_l = val_e_idx_l[valid_is_old_node_edge]
        self.val_label_l = val_label_l[valid_is_old_node_edge]
        print('#interactions in valid: ', len(self.val_src_l))

        test_src_l = src_l[valid_test_flag]
        test_dst_l = dst_l[valid_test_flag]
        test_ts_l = ts_l[valid_test_flag]
        test_e_idx_l = e_idx_l[valid_test_flag]
        test_label_l = label_l[valid_test_flag]
        # 类似的，测试集中的10000个样本，排除后剩下的样本数为1344
        test_is_old_node_edge = np.array([(a in self.valid_train_userset and b in self.valid_train_itemset) for a, b in zip(test_src_l, test_dst_l)])
        self.test_src_l = test_src_l[test_is_old_node_edge]
        self.test_dst_l = test_dst_l[test_is_old_node_edge]
        self.test_ts_l = test_ts_l[test_is_old_node_edge]
        self.test_e_idx_l = test_e_idx_l[test_is_old_node_edge]
        self.test_label_l = test_label_l[test_is_old_node_edge]
        print('#interaction in test: ', len(self.test_src_l))



        adj_list = [[] for _ in range(self.max_idx + 1)]
        for src, dst, eidx, ts in zip(self.train_src_l, self.train_dst_l, self.train_e_idx_l, self.train_ts_l):
            adj_list[src].append((dst, eidx, ts))
            adj_list[dst].append((src, eidx, ts))
        self.train_ngh_finder = NeighborFinder(adj_list, uniform=args.uniform)  # train_ngn_finder使用训练集的数据来查找邻居

        test_train_adj_list = [[] for _ in range(self.max_idx + 1)]
        for src, dst, eidx, ts in zip(self.train_src_l, self.train_dst_l, self.train_e_idx_l, self.train_ts_l):
            test_train_adj_list[src].append((dst, eidx, ts))
            test_train_adj_list[dst].append((src, eidx, ts))
        for src, dst, eidx, ts in zip(self.val_src_l, self.val_dst_l, self.val_e_idx_l, self.val_ts_l):
            test_train_adj_list[src].append((dst, eidx, ts))
            test_train_adj_list[dst].append((src, eidx, ts))
        self.test_train_ngh_finder = NeighborFinder(test_train_adj_list, uniform=args.uniform)  # test_train_ngh_finder使用训练集和验证集的数据来查找邻居


        # full graph with all the data for the test and validation purpose
        full_adj_list = [[] for _ in range(self.max_idx + 1)]
        for src, dst, eidx, ts in zip(src_l, dst_l, e_idx_l, ts_l):
            full_adj_list[src].append((dst, eidx, ts))
            full_adj_list[dst].append((src, eidx, ts))
        self.full_ngh_finder = NeighborFinder(full_adj_list, uniform=args.uniform)  # full_ngh_finder使用所有数据（包括验证机和测试集中被排除的）来查找邻居
        
        self.train_rand_sampler = RandEdgeSampler(self.train_src_l, self.train_dst_l, self.train_ts_l)
        self.val_rand_sampler = RandEdgeSampler(src_l, dst_l, ts_l)
        self.test_rand_sampler = RandEdgeSampler(src_l, dst_l, ts_l)
