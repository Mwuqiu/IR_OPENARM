"""Separate disconnected chassis parts for conservative convex distance queries.

Only the query model changes. Dynamics and rendered source meshes stay intact.
Each original triangle belongs to one component, hence its component's convex
hull contains it; this removes empty space between parts without shrinking them.
"""
import mujoco
import numpy as np


def connected_vertices(model, mesh):
    vertices=model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
    faces=model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh]+model.mesh_facenum[mesh]]
    parent=np.arange(len(vertices))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b,c in faces:
        r=root(a);parent[root(b)]=r;parent[root(c)]=r
    labels=np.array([root(i) for i in range(len(vertices))])
    return [vertices[labels==i].copy() for i in np.unique(labels)]


class BodyParts:
    def __init__(self, source, pairs):
        self.body=source.geom('openarm_body_link0_visual').id
        self.others=sorted({j if i==self.body else i for i,j in pairs if self.body in (i,j)})
        self.parts=connected_vertices(source,int(source.geom_dataid[self.body]))
        assets=[];bodies=[];self.sources=[]
        def add(vertices,original):
            n=len(self.sources);self.sources.append(original)
            coords=' '.join(format(float(v),'.17g') for v in vertices.ravel())
            assets.append(f'<mesh name="m{n}" vertex="{coords}"/>')
            bodies.append(f'<body mocap="true"><geom type="mesh" mesh="m{n}"/></body>')
        for vertices in self.parts:add(vertices,self.body)
        for geom in self.others:
            mesh=int(source.geom_dataid[geom]);a=source.mesh_vertadr[mesh]
            add(source.mesh_vert[a:a+source.mesh_vertnum[mesh]],geom)
        self.model=mujoco.MjModel.from_xml_string('<mujoco><asset>'+''.join(assets)+
            '</asset><worldbody>'+''.join(bodies)+'</worldbody></mujoco>')
        self.data=mujoco.MjData(self.model)
        self.pairs=np.array([(i,len(self.parts)+j) for i in range(len(self.parts))
                             for j in range(len(self.others))],dtype=int)

    def minimum(self, source_data, best):
        for n,original in enumerate(self.sources):
            self.data.mocap_pos[n]=source_data.geom_xpos[original]
            mujoco.mju_mat2Quat(self.data.mocap_quat[n],source_data.geom_xmat[original])
        mujoco.mj_fwdPosition(self.model,self.data)
        ii,jj=self.pairs.T
        lower=np.linalg.norm(self.data.geom_xpos[ii]-self.data.geom_xpos[jj],axis=1)-self.model.geom_rbound[ii]-self.model.geom_rbound[jj]
        for k in np.argsort(lower):
            if lower[k]>=best:break
            i,j=self.pairs[k]
            best=min(best,float(mujoco.mj_geomDistance(self.model,self.data,i,j,best,None)))
        return best
