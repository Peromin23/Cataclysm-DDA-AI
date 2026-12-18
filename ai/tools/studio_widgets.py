"""Lightweight Tk widgets; no extra graphical dependencies."""
import tkinter as tk
from tkinter import ttk


class GroupedNotebook(ttk.Notebook):
    GROUPS={
        "Обзор":("Экземпляры",),
        "Настройки":("Запуск","Нейросеть","Награды","Автономная работа"),
        "Обучение":("Обучение PPO","Учебные сценарии","Оценка поколений"),
        "Ручная игра / BC":("Демонстрации",),
        "Аналитика":("Мониторинг","Статистика","Память","История обучения","Навыки и выживание","Производительность"),
        "Библиотека":("Модели","Записи эпизодов","Ресурсы"),
        "Эксперименты":("Эксперименты",),
    }

    def __init__(self,parent,**kwargs):
        super().__init__(parent,**kwargs)
        self.group=None
        self.groups={}
        self.last={}
        self.nav=None
        self.var=tk.StringVar(value="Обзор")

    def initialize(self,nav):
        self.nav=nav
        for group,names in self.GROUPS.items():
            self.groups[group]=[p for p in self.tabs() if self.tab(p,"text") in names]
            if self.groups[group]:
                ttk.Radiobutton(nav,text=group,value=group,variable=self.var,
                                command=lambda g=group:self.show_group(g)).pack(side="left",padx=4)
        self.bind("<<NotebookTabChanged>>",self._remember,add="+")
        self.show_group("Обзор")

    def _remember(self,_event):
        selected=super().select()
        if self.group is not None and selected in self.groups[self.group]:
            self.last[self.group]=selected

    def show_group(self,group,target=None):
        if group not in self.groups or not self.groups[group]:
            return
        self.group=group
        self.var.set(group)
        visible=self.groups[group]
        target=target or self.last.get(group,visible[0])
        for page in visible:
            self.tab(page,state="normal")
        super().select(target)
        for page in self.tabs():
            if page not in visible:
                self.hide(page)

    def select(self,tab_id=None):
        if tab_id is None or self.group is None:
            return super().select(tab_id)
        if isinstance(tab_id,int):
            tab_id=self.tabs()[tab_id]
        page=str(tab_id)
        for group,pages in self.groups.items():
            if page in pages:
                self.show_group(group,page)
                return
        return super().select(tab_id)


def scroll_form(parent):
    shell=ttk.Frame(parent)
    canvas=tk.Canvas(shell,highlightthickness=0)
    scroll=ttk.Scrollbar(shell,orient="vertical",command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",fill="y")
    canvas.pack(side="left",fill="both",expand=True)
    inner=ttk.Frame(canvas,padding=12)
    item=canvas.create_window(0,0,anchor="nw",window=inner)
    inner.bind("<Configure>",lambda _:canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>",lambda e:canvas.itemconfigure(item,width=e.width))
    def wheel(event):
        if event.num==4:
            delta=-1
        elif event.num==5:
            delta=1
        else:
            delta=-1 if event.delta>0 else 1
        canvas.yview_scroll(delta*3,"units")
        return "break"
    # No global binding: it would steal scrolling from other pages/tables.
    canvas.bind("<MouseWheel>",wheel)
    canvas.bind("<Button-4>",wheel)
    canvas.bind("<Button-5>",wheel)
    inner.bind("<MouseWheel>",wheel)
    return shell,inner


def update_rows(tree, rows):
    """Stable IDs preserve selection, scroll and only update changed cells."""
    existing=set(tree.get_children())
    for i,(key,values,tags) in enumerate(rows):
        key=str(key)
        values=tuple(str(v) for v in values)
        tags=tuple(tags)
        if key in existing:
            existing.remove(key)
            old=tree.item(key)
            if tuple(map(str,old["values"]))!=values or tuple(old["tags"])!=tags:
                tree.item(key,values=values,tags=tags)
            if tree.index(key)!=i:
                tree.move(key,"",i)
        else:
            tree.insert("",i,iid=key,values=values,tags=tags)
    if existing:
        tree.delete(*existing)
