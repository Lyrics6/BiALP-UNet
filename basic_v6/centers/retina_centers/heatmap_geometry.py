"""Pixel-center geometry for the optional learned fovea experiment."""
from __future__ import annotations
import cv2
import numpy as np


def letterbox(image: np.ndarray,size: int=512):
    h,w=image.shape[:2]
    scale=min(size/w,size/h);rw,rh=round(w*scale),round(h*scale)
    left,top=(size-rw)//2,(size-rh)//2
    out=np.zeros((size,size,3),np.uint8)
    out[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_AREA)
    return out,dict(original_size=[w,h],resized_size=[rw,rh],padding=[left,top],size=size)


def original_to_network(points,geometry):
    points=np.asarray(points,dtype=np.float64)
    ratio=np.asarray(geometry['resized_size'])/geometry['original_size']
    return (points+.5)*ratio-.5+geometry['padding']


def network_to_original(points,geometry):
    points=np.asarray(points,dtype=np.float64)
    ratio=np.asarray(geometry['resized_size'])/geometry['original_size']
    return (points-geometry['padding']+.5)/ratio-.5


def decode_heatmaps(maps,input_size=512):
    """Decode each 2D map, refining its maximum by a log-quadratic fit."""
    maps=np.asarray(maps,float)
    if maps.ndim==2:maps=maps[None]
    if maps.ndim!=3 or not np.isfinite(maps).all():raise ValueError('Expected finite KxHxW heatmaps')
    points=[]
    for heat in maps:
        h,w=heat.shape;y,x=np.unravel_index(np.argmax(heat),heat.shape)
        log=np.log(np.maximum(heat,1e-30));dx=dy=0.
        if 0<x<w-1:
            a,b,c=log[y,x-1],log[y,x],log[y,x+1];den=a-2*b+c
            if den < -1e-8:dx=float(np.clip(.5*(a-c)/den,-1,1))
        if 0<y<h-1:
            a,b,c=log[y-1,x],log[y,x],log[y+1,x];den=a-2*b+c
            if den < -1e-8:dy=float(np.clip(.5*(a-c)/den,-1,1))
        points.append([(x+dx+.5)*input_size/w-.5,(y+dy+.5)*input_size/h-.5])
    return np.asarray(points)
