from lib.test.evaluation.environment import EnvSettings
from lib.release_paths import ROOT, DATA, OUTPUT, COESOT_DATA
def local_env_settings():
    s = EnvSettings()
    s.prj_dir = str(ROOT)
    s.save_dir = str(OUTPUT)
    s.network_path = str(OUTPUT / 'test/networks')
    s.results_path = str(OUTPUT / 'test/tracking_results')
    s.result_plot_path = str(OUTPUT / 'test/result_plots')
    s.segmentation_path = str(OUTPUT / 'test/segmentation_results')
    s.fe240_path = str(DATA)
    s.coesot_path = str(COESOT_DATA)
    return s
