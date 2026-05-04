from django.contrib import admin
from .models import UserRegister

@admin.register(UserRegister)
class UserRegisterAdmin(admin.ModelAdmin):
    list_display = ('username', 'email', 'contact')
