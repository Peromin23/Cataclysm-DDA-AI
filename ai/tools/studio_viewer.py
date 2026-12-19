"""Read-only, lossless frame viewer. All decoding is on the read worker."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
from PIL import Image,ImageTk


class FrameViewer:
    def __init__(self,parent,readers,key,title,count,loader):
        if count<1:
            raise ValueError("Нет записанных кадров")
        self.readers,self.key,self.loader=readers,key,loader
        self.count=count
        self.closed=False
        self.serial=0
        self.loaded=None
        self.playing=False
        self.timer=None
        self.resize_timer=None
        self.photo=None
        self.index=0
        self.win=tk.Toplevel(parent)
        self.win.title(title)
        self.win.geometry(f"{min(1000,self.win.winfo_screenwidth()-24)}x{min(720,self.win.winfo_screenheight()-90)}")
        self.win.protocol("WM_DELETE_WINDOW",self.close)
        self.caption=tk.StringVar(value="Загрузка…")
        ttk.Label(self.win,textvariable=self.caption,wraplength=920).pack(fill='x',padx=8,pady=4)
        container=ttk.Frame(self.win)
        container.pack(fill='both',expand=True)
        self.canvas=tk.Canvas(container,bg="#181818",highlightthickness=0)
        x=ttk.Scrollbar(container,orient='horizontal',command=self.canvas.xview)
        y=ttk.Scrollbar(container,orient='vertical',command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=x.set,yscrollcommand=y.set)
        x.pack(side='bottom',fill='x');y.pack(side='right',fill='y');self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',self.resize)
        self.position=tk.DoubleVar(value=0)
        ttk.Scale(self.win,from_=0,to=max(0,count-1),variable=self.position,command=self.request).pack(fill='x',padx=8,pady=4)
        row=ttk.Frame(self.win);row.pack(fill='x',padx=8,pady=4)
        self.play_button=ttk.Button(row,text='▶',command=self.toggle)
        for label,fn in (('←',lambda:self.seek(self.index-1)),('→',lambda:self.seek(self.index+1)),('Следующее изменение',self.next_changed)):
            ttk.Button(row,text=label,command=fn).pack(side='left',padx=2)
        self.play_button.pack(side='left',padx=2)
        self.speed=tk.StringVar(value='4')
        ttk.Combobox(row,textvariable=self.speed,values=('1','2','4','8'),width=3,state='readonly').pack(side='left')
        ttk.Label(row,text='кадров/с').pack(side='left')
        self.zoom=tk.StringVar(value='Вписать')
        z=ttk.Combobox(row,textvariable=self.zoom,values=('Вписать','1:1','2x'),width=9,state='readonly')
        z.pack(side='left',padx=6);z.bind('<<ComboboxSelected>>',lambda _:self.render())
        self.compare=tk.BooleanVar(value=False)
        ttk.Checkbutton(row,text='До / после',variable=self.compare,command=self.render).pack(side='left')
        ttk.Button(row,text='PNG…',command=self.save).pack(side='right')
        self.seek(0)

    def alive(self):
        return not self.closed and self.win.winfo_exists()

    def close(self):
        self.closed=True
        self.playing=False
        for timer in (self.timer,self.resize_timer):
            if timer is not None:
                self.win.after_cancel(timer)
        self.loaded=None
        self.photo=None
        self.loader=None
        self.win.destroy()

    def resize(self,_):
        if self.resize_timer is not None:
            self.win.after_cancel(self.resize_timer)
        self.resize_timer=self.win.after(80,self.redraw)

    def redraw(self):
        self.resize_timer=None
        self.render()

    def seek(self,index):
        self.position.set(max(0,min(self.count-1,int(index))))
        self.request(self.position.get())

    def request(self,value):
        if not self.alive():
            return
        i=max(0,min(self.count-1,int(float(value))))
        if self.timer is not None:
            self.win.after_cancel(self.timer)
            self.timer=None
        self.index=i
        self.serial+=1
        serial=self.serial
        loader=self.loader
        self.caption.set(f"Загрузка {i+1}/{self.count}…")
        self.readers.request(self.key,lambda:(i,loader(i)),lambda result:self.accept(serial,result),
                             lambda exc:self.failure(serial,exc))

    def failure(self,serial,exc):
        if self.alive() and serial==self.serial:
            self.playing=False
            self.play_button.configure(text='▶')
            self.caption.set(str(exc))

    def accept(self,serial,result):
        if not self.alive() or serial!=self.serial:
            return
        i,data=result
        self.index=i;self.position.set(i)
        self.loaded=data
        self.caption.set(f"{i+1}/{self.count} | {data[2]}")
        self.render()
        if self.playing:
            if i>=self.count-1:
                self.toggle()
            else:
                if self.timer is not None:self.win.after_cancel(self.timer)
                self.timer=self.win.after(1000//int(self.speed.get()),self.advance)

    def advance(self):
        self.timer=None
        if self.playing:self.seek(self.index+1)

    def toggle(self):
        self.playing=not self.playing
        self.play_button.configure(text='Ⅱ' if self.playing else '▶')
        if self.timer is not None:
            self.win.after_cancel(self.timer);self.timer=None
        if self.playing:
            self.seek(0 if self.index==self.count-1 else self.index)

    def next_changed(self):
        if not self.alive():return
        if self.playing:self.toggle()
        self.serial+=1
        serial=self.serial
        start=self.index+1
        end=min(self.count,start+128)
        loader=self.loader
        def search():
            for i in range(start,end):
                data=loader(i)
                if data[1] is not None and not np.array_equal(data[0],data[1]):
                    return i,data
            return None
        def done(result):
            if not self.alive() or serial!=self.serial:return
            if result is None:self.caption.set('В следующих 128 переходах нет изменения / достигнут конец')
            else:self.accept(serial,result)
        self.caption.set('Поиск изменившегося кадра…')
        self.readers.request(self.key,search,done,lambda exc:self.failure(serial,exc))

    def render(self):
        if not self.alive() or self.loaded is None:return
        before,after,_=self.loaded
        a=Image.fromarray(before.transpose(1,2,0))
        if self.compare.get() and after is not None:
            b=Image.fromarray(after.transpose(1,2,0))
            im=Image.new('RGB',(a.width+b.width+4,max(a.height,b.height)),(90,90,90))
            im.paste(a,(0,0));im.paste(b,(a.width+4,0))
        else:
            im=a
        scale=1 if self.zoom.get()=='1:1' else 2 if self.zoom.get()=='2x' else min(max(1,self.canvas.winfo_width())/im.width,max(1,self.canvas.winfo_height())/im.height)
        im=im.resize((max(1,int(im.width*scale)),max(1,int(im.height*scale))),Image.Resampling.NEAREST)
        self.photo=ImageTk.PhotoImage(im)
        self.canvas.delete('all')
        self.canvas.create_image(0,0,anchor='nw',image=self.photo)
        self.canvas.configure(scrollregion=(0,0,im.width,im.height))

    def save(self):
        if self.loaded is None:return
        target=filedialog.asksaveasfilename(parent=self.win,defaultextension='.png',filetypes=[('PNG','*.png')])
        if target:
            # Always save original observation, never display interpolation.
            Image.fromarray(self.loaded[0].transpose(1,2,0)).save(target,format='PNG')
            self.caption.set('Сохранён исходный RGB: '+str(Path(target).name))
