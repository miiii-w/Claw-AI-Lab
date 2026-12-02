"""A reachable real training method counts; unused or metadata methods do not."""
from researchclaw.pipeline.codegen.readiness import _has_training_entrypoint

def test_main_reaches_real_training_through_class_method():
    files = {"main.py": """
class Engine:
    def train_step(self, batch):
        loss = self.forward(batch)
        loss.backward()
        self.optimizer.step()
def train_condition(engine):
    for batch in [1, 2]:
        engine.train_step(batch)
def main():
    train_condition(Engine())
if __name__ == '__main__':
    main()
"""}
    assert _has_training_entrypoint(files)

def test_unused_training_class_does_not_make_an_audit_script_train():
    files = {"main.py": """
class Engine:
    def train_step(self, batch):
        self.optimizer.step()
def main():
    print('audit only')
main()
"""}
    assert not _has_training_entrypoint(files)

def test_reachable_metadata_method_still_does_not_count_as_training():
    files = {"main.py": """
class Engine:
    def train_step(self, batch):
        return {'status': 'PASS'}
def main():
    Engine().train_step([1])
main()
"""}
    assert not _has_training_entrypoint(files)

def test_ambiguous_unused_training_method_is_not_assumed_reachable():
    files = {"main.py": """
class Audit:
    def train_step(self, batch):
        return {'status': 'PASS'}
class UnusedTraining:
    def train_step(self, batch):
        self.optimizer.step()
def main():
    Audit().train_step([1])
main()
"""}
    assert not _has_training_entrypoint(files)
