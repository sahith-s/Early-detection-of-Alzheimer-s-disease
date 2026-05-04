from django.db import models

class UserRegister(models.Model):
    username = models.CharField(max_length=100, unique=True)
    password = models.CharField(max_length=100)
    contact  = models.CharField(max_length=20)
    email    = models.EmailField()
    address  = models.TextField()

    class Meta:
        db_table = 'register'

    def __str__(self):
        return self.username
