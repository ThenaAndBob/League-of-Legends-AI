"""
Feature registry: every model input gets a fixed column number (ID) that never changes.

The original vectorise() numbers one-hot columns by position in the SORTED list of names, so a
new player, team or champion moves every later column. Here:

  - The first run numbers columns exactly like the original: columns in oneLine order, each
    one-hot block in sorted order. So a full first run gives the same layout as vectorised/all.csv
    (minus the ignored columns, as ai.py does).
  - Later runs add new names at the END. Old IDs never move, so old rows stay valid and only gain
    zero columns on the right, and a trained model can be widened (see widen.py).

One-hot groups share one vocabulary, as in the original: e.g. all 30 ban/pick columns use one
champion list, so a champion first seen in a ban also gets a column in every role-pick block.
"""
import json


class FeatureRegistry:
    def __init__(self, columns, groups, input_mask):
        self.columns = list(columns)                 # oneLine column labels (labels repeat for players)
        self.groups = [list(g) for g in groups]      # each group: oneLine positions sharing one vocabulary
        self.input_mask = list(input_mask)           # True where the column is a model input
        self.group_of = {p: gi for gi, g in enumerate(self.groups) for p in g}
        self.vocab = [[] for _ in self.groups]       # per group: names in the order they got IDs
        self.numeric_id = {}                         # position -> ID  (numeric input columns)
        self.onehot_id = {}                          # position -> {name: ID}  (one-hot input columns)
        self.n_features = 0
        self._lower = None

    # ------------------------------------------------------------------ building ----
    def bootstrap(self, values_per_group):
        """First run: number columns like the original vectorise (oneLine order, sorted names)."""
        assert self.n_features == 0, "bootstrap only on an empty registry"
        for gi, vals in enumerate(values_per_group):
            self.vocab[gi] = sorted(vals)
        for p, is_input in enumerate(self.input_mask):
            if not is_input:
                continue
            gi = self.group_of.get(p)
            if gi is None:
                self.numeric_id[p] = self.n_features
                self.n_features += 1
            else:
                self.onehot_id[p] = {}
                for name in self.vocab[gi]:
                    self.onehot_id[p][name] = self.n_features
                    self.n_features += 1
        self._lower = None

    def grow(self, values_per_group):
        """Later runs: names not seen before get new IDs at the end. Returns {group: [new names]}."""
        added = {}
        for gi, vals in enumerate(values_per_group):
            known = set(self.vocab[gi])
            new = sorted(v for v in vals if v not in known)
            if not new:
                continue
            added[gi] = new
            self.vocab[gi].extend(new)
            for p in self.groups[gi]:
                if self.input_mask[p]:
                    for name in new:
                        self.onehot_id[p][name] = self.n_features
                        self.n_features += 1
        self._lower = None
        return added

    # ------------------------------------------------------------------ encoding ----
    def encode(self, row, convert, grow=False):
        """One oneLine row (strings, after fix_winner/format) -> (IDs, values) of the non-zero inputs.
        With grow=False (predictions), a name not in the registry is zeroed out with a message."""
        ids, vals = [], []
        for p, is_input in enumerate(self.input_mask):
            if not is_input:
                continue
            item = row[p]
            if p in self.onehot_id:
                if item == "":
                    continue
                fid = self.onehot_id[p].get(item)
                if fid is None:
                    fid = self._case_insensitive(p, item)
                if fid is None:
                    print(f"Name '{item}' in column '{self.label(p)}' was not recognised and was zeroed out")
                    continue
                ids.append(fid); vals.append(1.0)
            else:
                v = convert(item)
                if v != 0:
                    ids.append(self.numeric_id[p]); vals.append(v)
        return ids, vals

    def _case_insensitive(self, p, item):
        # same fallback as the original vectorise: match ignoring case
        if self._lower is None:
            self._lower = {}
        if p not in self._lower:
            self._lower[p] = {}
            for name, fid in self.onehot_id[p].items():
                self._lower[p].setdefault(name.lower(), fid)
        return self._lower[p].get(item.lower())

    # ------------------------------------------------------------------ names ----
    def label(self, p):
        """Column label, with #k for the k-th player's copy of a player column (k = 0..9)."""
        lab = self.columns[p]
        k = sum(1 for q in range(p) if self.columns[q] == lab)
        return lab if self.columns.count(lab) == 1 else f"{lab}#{k}"

    def feature_names(self):
        names = [None] * self.n_features
        for p, fid in self.numeric_id.items():
            names[fid] = self.label(p)
        for p, m in self.onehot_id.items():
            lab = self.label(p)
            for name, fid in m.items():
                names[fid] = f"{lab}={name}"
        return names

    # ------------------------------------------------------------------ save/load ----
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"columns": self.columns, "groups": self.groups, "input_mask": self.input_mask,
                       "vocab": self.vocab, "n_features": self.n_features,
                       "numeric_id": {str(k): v for k, v in self.numeric_id.items()},
                       "onehot_id": {str(k): v for k, v in self.onehot_id.items()}}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        r = cls(d["columns"], d["groups"], d["input_mask"])
        r.vocab, r.n_features = d["vocab"], d["n_features"]
        r.numeric_id = {int(k): v for k, v in d["numeric_id"].items()}
        r.onehot_id = {int(k): v for k, v in d["onehot_id"].items()}
        return r
