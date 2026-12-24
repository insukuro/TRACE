from trace_studio.evaluation.metrics import work_metrics, time_metrics


def test_work_metrics_example():
    result = work_metrics(59.7285, 48.0, 115, 115, 115, 115)
    assert round(result["acceleration"], 5) == 1.24434


def test_dnf_no_acceleration():
    result = work_metrics(60.0, 50.0, 114, 114, 115, 115)
    assert result["status"] == "DNF"


def test_time_difference():
    result = time_metrics(30.0, 36.0, 1.0)
    assert result["difference_percentage_points"] == 10.0
