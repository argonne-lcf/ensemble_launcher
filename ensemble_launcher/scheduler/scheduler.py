from logging import Logger

from .resource import ClusterResource, LocalClusterResource


class Scheduler:
    """
    Class responsible for assigning a certain task onto resource.
    The resources of the scheduler could be updated
    """
    def __init__(self, logger: Logger, cluster_resource: LocalClusterResource):
        self.logger = logger
        self._cluster_resource = cluster_resource
        
    def assign(self, *args, **kwargs):
        raise NotImplementedError
    
    @property
    def cluster(self):
        return self._cluster_resource

    @cluster.setter
    def cluster(self, value: ClusterResource):
        self._cluster_resource = value
    
    def get_cluster_status(self):
        """Returns the current status of the cluster"""
        return self._cluster_resource.get_status()
