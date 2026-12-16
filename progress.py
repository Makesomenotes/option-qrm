from time import monotonic


class Progress:
    """Emit bounded-rate, line-oriented progress suitable for terminals and logs."""
    def __init__(self, label, total, interval=10):
        self.label = label
        self.total = total
        self.start = self.last = monotonic()
        self.interval = interval
        print(f'{label}: 0/{total}', flush=True)

    def update(self, done):
        now = monotonic()
        if not done or (done < self.total and now-self.last < self.interval):
            return
        elapsed = now-self.start
        eta = max(0, round(elapsed*(self.total-done)/done))
        print(f'{self.label}: {done}/{self.total} ({done/self.total:.1%}), '
              f'осталось примерно {eta//60} мин {eta%60} с', flush=True)
        self.last = now
