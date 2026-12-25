import time

import numpy as np
from scipy.special import expit

import oracles


class GDClassifier:

    def __init__(
        self, loss_function, step_alpha=1, step_beta=0,
        tolerance=1e-5, max_iter=1000, **kwargs
    ):

        if loss_function == 'binary_logistic':
            self.oracle = oracles.BinaryLogistic(**kwargs)
        else:
            raise ValueError('Unknown loss function: {}'.format(loss_function))
        self.loss_function = loss_function
        self.step_alpha = step_alpha
        self.step_beta = step_beta
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.w = None

    def _init_weights(self, X, w_0):
        if w_0 is None:
            return np.zeros(X.shape[1])
        return np.array(w_0, dtype=float)

    def fit(self, X, y, w_0=None, trace=False, X_val=None, y_val=None):
        w = self._init_weights(X, w_0)
        history = {'time': [], 'func': []}
        use_val = X_val is not None and y_val is not None
        if use_val:
            history['acc'] = []
            history['func_val'] = []

        f_old = self.oracle.func(X, y, w)
        if trace:
            self.w = w
            self._log_gd(history, 0.0, f_old, use_val, X_val, y_val)

        t_prev = time.time()
        for k in range(1, self.max_iter + 1):
            lr = self.step_alpha / (k ** self.step_beta)
            w = w - lr * self.oracle.grad(X, y, w)
            f_new = self.oracle.func(X, y, w)

            if trace:
                self.w = w
                t_now = time.time()
                self._log_gd(history, t_now - t_prev, f_new, use_val, X_val, y_val)
                t_prev = time.time()

            converged = abs(f_new - f_old) < self.tolerance
            f_old = f_new
            if converged:
                break

        self.w = w
        if trace:
            return history

    def _log_gd(self, history, dt, f, use_val, X_val, y_val):
        history['time'].append(dt)
        history['func'].append(f)
        if use_val:
            history['acc'].append(np.mean(self.predict(X_val) == y_val))
            history['func_val'].append(self.oracle.func(X_val, y_val, self.w))

    def predict(self, X):
        scores = X.dot(self.w)
        return np.where(scores > 0, 1, -1)

    def predict_proba(self, X):
        p = expit(X.dot(self.w))
        return np.column_stack((1 - p, p))

    def get_objective(self, X, y):
        return self.oracle.func(X, y, self.w)

    def get_gradient(self, X, y):
        return self.oracle.grad(X, y, self.w)

    def get_weights(self):
        return self.w


class SGDClassifier(GDClassifier):
    def __init__(
        self, loss_function, batch_size, step_alpha=1, step_beta=0,
        tolerance=1e-5, max_iter=1000, random_seed=153, **kwargs
    ):
        super().__init__(
            loss_function, step_alpha=step_alpha, step_beta=step_beta,
            tolerance=tolerance, max_iter=max_iter, **kwargs
        )
        self.batch_size = batch_size
        self.random_seed = random_seed

    def fit(self, X, y, w_0=None, trace=False, log_freq=1,
            X_val=None, y_val=None):
        np.random.seed(self.random_seed)

        w = self._init_weights(X, w_0)
        n = X.shape[0]
        use_val = X_val is not None and y_val is not None

        history = {'epoch_num': [], 'time': [], 'func': [], 'weights_diff': []}
        if use_val:
            history['acc'] = []
            history['func_val'] = []

        f_last = self.oracle.func(X, y, w)
        w_last = w.copy()
        last_log_epoch = 0.0
        processed = 0
        k = 0

        if trace:
            self.w = w
            self._log_sgd(history, 0.0, 0.0, f_last, 0.0, use_val, X_val, y_val)

        t_prev = time.time()
        done = False
        for _ in range(self.max_iter):
            perm = np.random.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                k += 1
                lr = self.step_alpha / (k ** self.step_beta)
                w = w - lr * self.oracle.grad(X[idx], y[idx], w)
                processed += len(idx)

                epoch = processed / n
                if epoch - last_log_epoch > log_freq:
                    f_new = self.oracle.func(X, y, w)
                    if trace:
                        self.w = w
                        diff = float(np.sum((w - w_last) ** 2))
                        self._log_sgd(history, epoch, time.time() - t_prev,
                                      f_new, diff, use_val, X_val, y_val)
                    w_last = w.copy()
                    last_log_epoch = epoch
                    converged = abs(f_new - f_last) < self.tolerance
                    f_last = f_new
                    if trace:
                        t_prev = time.time()
                    if converged:
                        done = True
                        break
            if done:
                break

        self.w = w
        if trace:
            return history

    def _log_sgd(self, history, epoch, dt, f, diff, use_val, X_val, y_val):
        history['epoch_num'].append(epoch)
        history['time'].append(dt)
        history['func'].append(f)
        history['weights_diff'].append(diff)
        if use_val:
            history['acc'].append(np.mean(self.predict(X_val) == y_val))
            history['func_val'].append(self.oracle.func(X_val, y_val, self.w))
