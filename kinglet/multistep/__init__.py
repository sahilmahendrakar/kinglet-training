"""Multi-step tasks: the action decision model picks the next step toward a goal, over and over.

prompt.py: what the model reads and the extra options (keys, scrolling, wait / stuck / done).
teacher.py: a larger model that does the practice tasks. loop.py: one practice run, with the teacher or
with Kinglet picking. dagger.py: Kinglet does the task and the teacher labels every screen it reaches.
record.py: the runs on disk and the training rows made from them. examples.py: rows -> training examples.
"""
