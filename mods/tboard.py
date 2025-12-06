import os
import datetime
import tensorflow as tf


class TBoard:
    def __init__(self, output_path):
        self.current_time = datetime.datetime.now().strftime('%Y-%m-%d_%H_%M_%S')
        self.train_log_dir = os.path.join(output_path, 'logs', 'gradient_tape/' + self.current_time + '/train')
        self.test_log_dir = os.path.join(output_path, 'logs', 'gradient_tape/' + self.current_time + '/test')
        self.lr_log_dir = os.path.join(output_path, 'logs', 'gradient_tape/' + self.current_time + '/lr')
        self.filter_survival_log_dir = os.path.join(output_path, 'logs', 'gradient_tape/' +
                                                    self.current_time + '/filter_survival')
        self.trace_log_dir = os.path.join(output_path, 'logs', 'traces/' + self.current_time + '/func')

        self.train_summary_writer = tf.summary.create_file_writer(self.train_log_dir)
        self.test_summary_writer = tf.summary.create_file_writer(self.test_log_dir)
        self.lr_summary_writer = tf.summary.create_file_writer(self.lr_log_dir)
        self.filter_survival_summary_writer = tf.summary.create_file_writer(self.filter_survival_log_dir)
        self.trace_writer = tf.summary.create_file_writer(self.trace_log_dir)

    def write_train(self, results, step):
        with self.train_summary_writer.as_default():
            [tf.summary.scalar(key, result, step=step) for key, result in results.items()]

    def write_test(self, results, step):
        with self.test_summary_writer.as_default():
            [tf.summary.scalar(key, result, step=step) for key, result in results.items()]

    def write_lr(self, results, step):
        with self.lr_summary_writer.as_default():
            [tf.summary.scalar(key, result, step=step) for key, result in results.items()]

    def write_filter_survival(self, results, step):
        with self.filter_survival_summary_writer.as_default():
            [tf.summary.scalar(key, result, step=step) for key, result in results.items()]

    @staticmethod
    def start_tracing(graph_on=False, profiling=False):
        tf.summary.trace_on(graph=graph_on, profiler=profiling)

    def export_trace(self, tracename):
        with self.trace_writer.as_default():
            tf.summary.trace_export(
                name=tracename,
                step=0,
                profiler_outdir=self.trace_log_dir)
            tf.summary.trace_off()
